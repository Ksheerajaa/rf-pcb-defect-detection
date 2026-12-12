"""
PCB / IC Fault Detection on the MIIC dataset using PatchCore.

PatchCore (Roth et al., CVPR 2022) is a state-of-the-art unsupervised anomaly
detection method for industrial inspection. It uses a frozen ImageNet-pretrained
CNN as a patch feature extractor, stores a coreset-subsampled "memory bank" of
normal-image features, and scores a test image by the nearest-neighbour distance
of its patches to that memory bank. No anomaly labels are used for training,
which suits the MIIC imbalance (25,160 normal vs 116 abnormal).

Runs on CUDA (torch) when available.
"""
import os, time, glob, random, argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

# ----------------------------- config --------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (this file lives in src/)
TRAIN_DIR = os.path.join(ROOT, "data", "Anomaly_train")
TEST_NORMAL_DIR = os.path.join(ROOT, "data", "Anomaly_test", "normal_img")
TEST_ABNORMAL_DIR = os.path.join(ROOT, "data", "Anomaly_test", "abnormal_img")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
IMG_SIZE = int(os.environ.get("IMG_SIZE", 256))
N_TRAIN = int(os.environ.get("N_TRAIN", 1500))      # normal images for memory bank
CORESET_RATIO = float(os.environ.get("CORESET_RATIO", 0.10))  # patches kept in bank
N_NEIGHBORS = 9         # k for re-weighted anomaly score
BATCH = int(os.environ.get("BATCH", 8))
CHUNK = int(os.environ.get("CHUNK", 2048))          # cdist row-chunk (VRAM control)
TEST_LIMIT = int(os.environ.get("TEST_LIMIT", 0))   # >0 caps test imgs/class (smoke test)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------- data ----------------------------------------
_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=3),     # MIIC images are grayscale
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class ImgList(Dataset):
    def __init__(self, paths):
        self.paths = paths
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        return _tf(Image.open(self.paths[i]).convert("RGB")), self.paths[i]


def list_train_normals():
    all_imgs = glob.glob(os.path.join(TRAIN_DIR, "*.jpg"))
    # abnormal images in the train folder are named *abnormal*; exclude them.
    normals = [p for p in all_imgs if "abnormal" not in os.path.basename(p).lower()]
    return sorted(normals)


# --------------------------- feature extractor ------------------------------
class PatchFeatureExtractor(torch.nn.Module):
    """WideResNet50-2, returns concatenated layer2 + layer3 patch features
    (local neighbourhood aggregated, layer3 spatial grid)."""
    def __init__(self):
        super().__init__()
        m = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.body = m
        self.feat = {}
        m.layer2.register_forward_hook(self._hook("layer2"))
        m.layer3.register_forward_hook(self._hook("layer3"))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
    def _hook(self, name):
        def fn(_, __, out): self.feat[name] = out
        return fn
    @torch.no_grad()
    def forward(self, x):
        self.feat = {}
        self.body(x)
        f2, f3 = self.feat["layer2"], self.feat["layer3"]
        # local neighbourhood aggregation (avg pool 3x3, stride 1)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        # align layer2 to layer3 spatial size, concatenate channels
        f2 = F.interpolate(f2, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        emb = torch.cat([f2, f3], dim=1)                 # (B, C, H, W)
        B, C, H, W = emb.shape
        emb = emb.permute(0, 2, 3, 1).reshape(B, H * W, C)   # (B, HW, C)
        return emb, (H, W)


# --------------------------- coreset subsampling ----------------------------
def greedy_coreset(features_cpu, ratio, proj_dim=128):
    """Greedy k-center coreset on a CPU (N, C) feature matrix -> kept row indices.
    Memory-safe: the full matrix stays in CPU RAM (fp16); only a low-dim random
    projection (N x proj_dim) is held on the GPU for fast distance computation."""
    N = features_cpu.shape[0]
    n_keep = max(1, int(N * ratio))
    g = torch.Generator().manual_seed(SEED)
    proj = torch.randn(features_cpu.shape[1], proj_dim, generator=g)
    proj = (proj / proj.norm(dim=0, keepdim=True)).to(DEVICE)
    # project in chunks (CPU fp16 -> GPU fp32 low-dim)
    f = torch.empty(N, proj_dim, device=DEVICE)
    for s in range(0, N, 16384):
        f[s:s+16384] = features_cpu[s:s+16384].float().to(DEVICE) @ proj
    selected = [int(torch.randint(0, N, (1,), generator=g))]
    min_dist = torch.cdist(f, f[selected[-1]:selected[-1]+1]).squeeze(1)
    for _ in range(n_keep - 1):
        idx = int(torch.argmax(min_dist))
        selected.append(idx)
        min_dist = torch.minimum(min_dist, torch.cdist(f, f[idx:idx+1]).squeeze(1))
    del f
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    return torch.tensor(selected)


# ----------------------------- pipeline -------------------------------------
def embed_all(model, paths, desc):
    loader = DataLoader(ImgList(paths), batch_size=BATCH, shuffle=False, num_workers=0)
    embs, grid = [], None
    t0 = time.time()
    for i, (x, _) in enumerate(loader):
        e, grid = model(x.to(DEVICE))
        embs.append(e.cpu())
        if (i + 1) % 20 == 0:
            print(f"  [{desc}] {(i+1)*BATCH}/{len(paths)} imgs  ({time.time()-t0:.0f}s)", flush=True)
    return torch.cat(embs, 0), grid     # (n_imgs, HW, C), (H,W)


def main():
    print(f"Device: {DEVICE} | torch {torch.__version__} | "
          f"{torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'CPU'}")
    model = PatchFeatureExtractor().to(DEVICE)

    # ---- build memory bank from normal training images ----
    normals = list_train_normals()
    random.shuffle(normals)
    bank_paths = normals[:N_TRAIN]
    print(f"\nBuilding memory bank from {len(bank_paths)} normal images...")
    train_emb, grid = embed_all(model, bank_paths, "bank")
    C = train_emb.shape[-1]
    train_feats = train_emb.reshape(-1, C).half()              # CPU fp16 (N_patches, C)
    del train_emb
    print(f"Total normal patches: {train_feats.shape[0]:,}  | coreset {CORESET_RATIO:.0%}...")
    keep = greedy_coreset(train_feats, CORESET_RATIO)
    memory = train_feats[keep].float().to(DEVICE).contiguous()  # (M, C) on GPU
    print(f"Memory bank size: {memory.shape[0]:,} patches x {C} dims")

    # ---- score test images ----
    test_normal = sorted(glob.glob(os.path.join(TEST_NORMAL_DIR, "*.jpg")))
    test_abnormal = sorted(glob.glob(os.path.join(TEST_ABNORMAL_DIR, "*.jpg")))
    if TEST_LIMIT > 0:
        test_normal = test_normal[:TEST_LIMIT]; test_abnormal = test_abnormal[:TEST_LIMIT]
    test_paths = test_normal + test_abnormal
    y_true = np.array([0] * len(test_normal) + [1] * len(test_abnormal))
    print(f"\nScoring test set: {len(test_normal)} normal + {len(test_abnormal)} abnormal")

    scores = []
    loader = DataLoader(ImgList(test_paths), batch_size=BATCH, shuffle=False, num_workers=0)
    t0 = time.time()
    for i, (x, _) in enumerate(loader):
        emb, _ = model(x.to(DEVICE))                           # (B, HW, C)
        B, HW, _ = emb.shape
        q = emb.reshape(-1, C)                                  # (B*HW, C)
        # nearest memory-bank distance per patch (chunked to fit VRAM)
        d_min = torch.empty(q.shape[0], device=DEVICE)
        for s in range(0, q.shape[0], CHUNK):
            d = torch.cdist(q[s:s+CHUNK], memory)              # (chunk, M)
            d_min[s:s+CHUNK] = d.min(dim=1).values
        d_min = d_min.reshape(B, HW)
        # PatchCore image score: distance of the most-anomalous patch,
        # re-weighted by how isolated that patch is among its k memory neighbours.
        for b in range(B):
            patch_idx = int(torch.argmax(d_min[b]))
            star = emb[b, patch_idx]                           # (C,) top patch
            dn = torch.cdist(star[None], memory)[0]            # (M,)
            knn = torch.topk(dn, N_NEIGHBORS, largest=False).values
            w = 1.0 - torch.softmax(knn, dim=0)[0]             # re-weight factor
            scores.append(float((w * d_min[b].max()).cpu()))
        if (i + 1) % 20 == 0:
            print(f"  [test] {(i+1)*BATCH}/{len(test_paths)} ({time.time()-t0:.0f}s)", flush=True)
    scores = np.array(scores)

    # ---- metrics (AUROC is the threshold-independent model-quality metric) ----
    auroc = roc_auc_score(y_true, scores)

    def op_point(threshold):
        yp = (scores >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, yp).ravel()
        acc = (tp + tn) / len(y_true)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return dict(thr=float(threshold), acc=acc, prec=prec, rec=rec, f1=f1,
                    tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))

    fpr, tpr, thr = roc_curve(y_true, scores)
    # operating point A: max-F1 (balanced, best for this imbalance)
    cand = np.unique(scores)
    f1s = [op_point(t)["f1"] for t in cand]
    op_f1 = op_point(cand[int(np.argmax(f1s))])
    # operating point B: high-recall (Youden's J = max TPR-FPR)
    op_yj = op_point(thr[int(np.argmax(tpr - fpr))])

    np.save(os.path.join(OUT_DIR, "scores.npy"), scores)
    np.save(os.path.join(OUT_DIR, "y_true.npy"), y_true)

    # ---- per-image predictions CSV (using max-F1 threshold) ----
    import csv
    with open(os.path.join(OUT_DIR, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "true_label", "anomaly_score", "predicted"])
        for p, t, s in zip(test_paths, y_true, scores):
            w.writerow([os.path.basename(p), "defect" if t else "normal",
                        f"{s:.4f}", "defect" if s >= op_f1["thr"] else "normal"])

    # ---- tabular report ----
    print_report(dict(device=DEVICE, n_normal=len(test_normal), n_abnormal=len(test_abnormal),
                       bank=memory.shape[0], auroc=auroc, img_size=IMG_SIZE),
                 op_f1, op_yj, scores, y_true)

    # ---- anomaly heatmaps for sample defect images ----
    try:
        visualize(model, memory, C, test_abnormal[:6], op_f1["thr"])
    except Exception as e:
        print(f"[viz skipped: {e}]")


@torch.no_grad()
def visualize(model, memory, C, paths, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not paths:
        return
    fig, axes = plt.subplots(2, len(paths), figsize=(3 * len(paths), 6))
    if len(paths) == 1:
        axes = axes.reshape(2, 1)
    for j, p in enumerate(paths):
        x = _tf(Image.open(p).convert("RGB")).unsqueeze(0).to(DEVICE)
        emb, (H, W) = model(x)
        q = emb.reshape(-1, C)
        d = torch.cdist(q, memory).min(dim=1).values.reshape(H, W)
        amap = F.interpolate(d[None, None], size=(IMG_SIZE, IMG_SIZE),
                             mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        img = np.array(Image.open(p).convert("L").resize((IMG_SIZE, IMG_SIZE)))
        axes[0, j].imshow(img, cmap="gray"); axes[0, j].set_title(os.path.basename(p), fontsize=7)
        axes[0, j].axis("off")
        axes[1, j].imshow(img, cmap="gray")
        axes[1, j].imshow(amap, cmap="jet", alpha=0.5); axes[1, j].axis("off")
        axes[1, j].set_title(f"score {d.max():.2f}", fontsize=8)
    axes[0, 0].set_ylabel("input"); axes[1, 0].set_ylabel("anomaly map")
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "anomaly_heatmaps.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Saved heatmaps: {os.path.join('outputs','anomaly_heatmaps.png')}")


def print_report(m, f1op, yj, scores, y_true):
    norm_s = scores[y_true == 0]; ab_s = scores[y_true == 1]
    def hr(c="-"): return "+" + c*40 + "+" + "-"*15 + "+" + "-"*15 + "+"
    print("\n" + "="*72)
    print("  PCB / IC FAULT DETECTION RESULTS  -  MIIC dataset, PatchCore (WideResNet50)")
    print("="*72)

    # config table
    print(f"\nConfiguration:  device={m['device']}  input={m['img_size']}px  "
          f"memory-bank={m['bank']:,} patches  test={m['n_normal']}N+{m['n_abnormal']}D")

    # headline + two operating points
    print("\n" + hr("="))
    print(f"| {'Metric':<38} | {'Max-F1 op.':>13} | {'High-recall':>13} |")
    print(hr("="))
    print(f"| {'Image-level AUROC (threshold-free)':<38} | {m['auroc']:>13.4f} | {m['auroc']:>13.4f} |")
    print(hr())
    print(f"| {'Accuracy':<38} | {f1op['acc']*100:>12.2f}% | {yj['acc']*100:>12.2f}% |")
    print(f"| {'Precision':<38} | {f1op['prec']*100:>12.2f}% | {yj['prec']*100:>12.2f}% |")
    print(f"| {'Recall (defect detection rate)':<38} | {f1op['rec']*100:>12.2f}% | {yj['rec']*100:>12.2f}% |")
    print(f"| {'F1-score':<38} | {f1op['f1']:>13.4f} | {yj['f1']:>13.4f} |")
    print(f"| {'Threshold':<38} | {f1op['thr']:>13.4f} | {yj['thr']:>13.4f} |")
    print(hr())
    print("  Max-F1 = balanced operating point (recommended for this imbalance).")
    print("  High-recall = Youden's J, prioritises catching every defect.")

    # confusion matrix at max-F1
    print("\nConfusion matrix @ Max-F1 threshold:")
    print(hr())
    cm_hdr = "Actual \\ Predicted"
    print(f"| {cm_hdr:<38} | {'Normal':>13} | {'Defect':>13} |")
    print(hr())
    print(f"| {'Normal  ('+str(m['n_normal'])+' imgs)':<38} | {f1op['tn']:>13} | {f1op['fp']:>13} |")
    print(f"| {'Defect  ('+str(m['n_abnormal'])+' imgs)':<38} | {f1op['fn']:>13} | {f1op['tp']:>13} |")
    print(hr())

    print("\nAnomaly-score distribution:")
    print(hr())
    print(f"| {'Class':<38} | {'mean':>13} | {'max':>13} |")
    print(hr())
    print(f"| {'Normal':<38} | {norm_s.mean():>13.3f} | {norm_s.max():>13.3f} |")
    print(f"| {'Defect':<38} | {ab_s.mean():>13.3f} | {ab_s.max():>13.3f} |")
    print(hr())

    # CSV (fall back to a timestamped name if results.csv is locked, e.g. open in Excel)
    import csv
    csv_path = os.path.join(OUT_DIR, "results.csv")
    try:
        open(csv_path, "a").close()
    except PermissionError:
        csv_path = os.path.join(OUT_DIR, f"results_{m['img_size']}px.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "max_f1_operating_point", "high_recall_operating_point"])
        w.writerow(["AUROC", f"{m['auroc']:.4f}", f"{m['auroc']:.4f}"])
        w.writerow(["accuracy", f"{f1op['acc']:.4f}", f"{yj['acc']:.4f}"])
        w.writerow(["precision", f"{f1op['prec']:.4f}", f"{yj['prec']:.4f}"])
        w.writerow(["recall", f"{f1op['rec']:.4f}", f"{yj['rec']:.4f}"])
        w.writerow(["f1", f"{f1op['f1']:.4f}", f"{yj['f1']:.4f}"])
        w.writerow(["threshold", f"{f1op['thr']:.4f}", f"{yj['thr']:.4f}"])
        w.writerow(["TP", f1op['tp'], yj['tp']]); w.writerow(["FP", f1op['fp'], yj['fp']])
        w.writerow(["TN", f1op['tn'], yj['tn']]); w.writerow(["FN", f1op['fn'], yj['fn']])
    print(f"\nSaved: {os.path.basename(csv_path)}, predictions.csv, scores.npy")


if __name__ == "__main__":
    main()
