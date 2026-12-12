"""
Phase 4.4 — a second PatchCore memory-bank anomaly detector (Roth et al., CVPR
2022), fit on rf_pcb_dataset_v2's normal RF-board images. Parallel in method to
patchcore_miic.py (which this script imports from directly -- same feature
extractor, same coreset routine, same scoring formula -- do not touch that file,
its MIIC results stay as-is) but on the RF taxonomy's own data, for an
RF-specific unsupervised-anomaly AUROC number in the results table.

Two differences from patchcore_miic.py's setup, both necessary, not cosmetic:
  1. RF board photos are COLOR, not grayscale microscopy -- this script's
     transform skips the Grayscale(3) conversion patchcore_miic.py applies.
  2. Board-level fold discipline still applies here: the memory bank is built
     ONLY from normal images whose board is in the fold's train set, and scored
     against normal+defective images whose board is HELD OUT for that fold --
     otherwise the memory bank could partially "learn" a held-out board's
     specific background texture, the same leakage risk make_kfold_splits.py
     exists to prevent for the detector.

No defect labels are used anywhere in fitting -- consistent with PatchCore
being an unsupervised method; "defective" vs "normal" is only used at
scoring/evaluation time, exactly as in patchcore_miic.py.

Usage:
  python patchcore_rf.py --fold 0
  python patchcore_rf.py --fold 0 --img-size 384   (matches the MIIC run's
                                                      resolution ablation finding
                                                      that higher res helped)
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, csv, time, glob, random, argparse, re
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

from patchcore_miic import PatchFeatureExtractor, greedy_coreset, ImgList, embed_all

ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset_v2")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BOARD_RE = re.compile(r"(?:src|real)_RF(\d+)_")


def _tf(img_size):
    # RGB, no grayscale conversion (see module docstring) -- otherwise identical
    # normalization convention to patchcore_miic.py's transform.
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def board_of(fp):
    m = BOARD_RE.search(os.path.basename(fp))
    return int(m.group(1)) if m else None


def load_fold_paths(fold):
    """Returns (bank_paths, test_normal_paths, test_abnormal_paths), all absolute,
    respecting the same train/val board split as annotations_fold{fold}.csv."""
    ann_csv = os.path.join(DS, f"annotations_fold{fold}.csv")
    if not os.path.exists(ann_csv):
        raise SystemExit(f"{ann_csv} not found -- run make_kfold_splits.py --k <K> first")
    bank, test_n, test_a = [], [], []
    for r in csv.DictReader(open(ann_csv)):
        p = os.path.join(DS, r["filepath"])
        if r["split"] == "train" and r["label"] == "normal":
            bank.append(p)
        elif r["split"] == "val" and r["label"] == "normal":
            test_n.append(p)
        elif r["split"] == "val" and r["label"] == "defective":
            test_a.append(p)
    return bank, test_n, test_a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--img-size", dest="img_size", type=int, default=384)
    ap.add_argument("--coreset-ratio", dest="coreset_ratio", type=float, default=0.10)
    ap.add_argument("--n-neighbors", dest="n_neighbors", type=int, default=9)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=2048)
    args = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

    tf = _tf(args.img_size)

    class RGBImgList(ImgList):
        def __getitem__(self, i):
            return tf(Image.open(self.paths[i]).convert("RGB")), self.paths[i]

    print(f"Device: {DEVICE} | fold {args.fold} | img_size {args.img_size}")
    model = PatchFeatureExtractor().to(DEVICE)

    bank_paths, test_normal, test_abnormal = load_fold_paths(args.fold)
    print(f"memory bank: {len(bank_paths)} normal images (train-fold boards only)")
    print(f"test: {len(test_normal)} normal + {len(test_abnormal)} defective (held-out boards only)")
    if len(test_abnormal) == 0:
        raise SystemExit(f"fold {args.fold} has 0 held-out defective images -- check "
                          f"annotations_fold{args.fold}.csv, can't compute AUROC without both classes")

    def embed(paths, desc):
        loader = DataLoader(RGBImgList(paths), batch_size=args.batch, shuffle=False, num_workers=0)
        embs, grid = [], None
        t0 = time.time()
        for i, (x, _) in enumerate(loader):
            e, grid = model(x.to(DEVICE))
            embs.append(e.cpu())
            if (i + 1) % 20 == 0:
                print(f"  [{desc}] {(i+1)*args.batch}/{len(paths)} ({time.time()-t0:.0f}s)", flush=True)
        return torch.cat(embs, 0), grid

    train_emb, grid = embed(bank_paths, "bank")
    C = train_emb.shape[-1]
    train_feats = train_emb.reshape(-1, C).half()
    del train_emb
    print(f"total normal patches: {train_feats.shape[0]:,} | coreset {args.coreset_ratio:.0%}...")
    keep = greedy_coreset(train_feats, args.coreset_ratio)
    memory = train_feats[keep].float().to(DEVICE).contiguous()
    print(f"memory bank size: {memory.shape[0]:,} patches x {C} dims")

    test_paths = test_normal + test_abnormal
    y_true = np.array([0] * len(test_normal) + [1] * len(test_abnormal))
    scores = []
    loader = DataLoader(RGBImgList(test_paths), batch_size=args.batch, shuffle=False, num_workers=0)
    t0 = time.time()
    for i, (x, _) in enumerate(loader):
        emb, _ = model(x.to(DEVICE))
        B, HW, _ = emb.shape
        q = emb.reshape(-1, C)
        d_min = torch.empty(q.shape[0], device=DEVICE)
        for s in range(0, q.shape[0], args.chunk):
            d = torch.cdist(q[s:s + args.chunk], memory)
            d_min[s:s + args.chunk] = d.min(dim=1).values
        d_min = d_min.reshape(B, HW)
        for b in range(B):
            patch_idx = int(torch.argmax(d_min[b]))
            star = emb[b, patch_idx]
            dn = torch.cdist(star[None], memory)[0]
            knn = torch.topk(dn, args.n_neighbors, largest=False).values
            w = 1.0 - torch.softmax(knn, dim=0)[0]
            scores.append(float((w * d_min[b].max()).cpu()))
        if (i + 1) % 20 == 0:
            print(f"  [test] {(i+1)*args.batch}/{len(test_paths)} ({time.time()-t0:.0f}s)", flush=True)
    scores = np.array(scores)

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
    cand = np.unique(scores)
    f1s = [op_point(t)["f1"] for t in cand]
    op_f1 = op_point(cand[int(np.argmax(f1s))])
    op_yj = op_point(thr[int(np.argmax(tpr - fpr))])

    out_prefix = os.path.join(OUT_DIR, f"patchcore_rf_fold{args.fold}")
    np.save(out_prefix + "_scores.npy", scores)
    np.save(out_prefix + "_y_true.npy", y_true)
    with open(out_prefix + "_predictions.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "board", "true_label", "anomaly_score", "predicted"])
        for p, t, s in zip(test_paths, y_true, scores):
            w.writerow([os.path.basename(p), board_of(p), "defect" if t else "normal",
                        f"{s:.4f}", "defect" if s >= op_f1["thr"] else "normal"])

    print("\n" + "=" * 70)
    print(f"  RF-PatchCore (fold {args.fold}) -- RESULTS")
    print("=" * 70)
    print(f"AUROC (threshold-free): {auroc:.4f}")
    print(f"Max-F1 op:    acc={op_f1['acc']:.2%} prec={op_f1['prec']:.2%} "
          f"rec={op_f1['rec']:.2%} f1={op_f1['f1']:.4f} thr={op_f1['thr']:.3f}")
    print(f"Youden's-J op: acc={op_yj['acc']:.2%} prec={op_yj['prec']:.2%} "
          f"rec={op_yj['rec']:.2%} f1={op_yj['f1']:.4f} thr={op_yj['thr']:.3f}")
    print(f"saved -> {out_prefix}_scores.npy / _y_true.npy / _predictions.csv")
    return dict(fold=args.fold, auroc=auroc, n_normal=len(test_normal), n_abnormal=len(test_abnormal),
                bank=int(memory.shape[0]), op_f1=op_f1, op_yj=op_yj)


if __name__ == "__main__":
    main()
