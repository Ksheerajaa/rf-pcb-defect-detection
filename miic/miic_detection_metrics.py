"""
Detection-style evaluation of the MIIC anomaly model, to report the SAME metrics
as the YOLOv8 section: Precision, Recall, mAP@50, mAP@50-95.

The MIIC model is image-level/anomaly-segmentation, not a box detector. To make it
comparable, each anomaly heatmap is converted into predicted "defect" boxes
(threshold -> connected components, score = peak anomaly value in the region).
Ground-truth boxes are derived from the dataset's pixel masks. A single-class
(defect) COCO-style mAP is then computed.

Run (matches the 384px setting used elsewhere):
  IMG_SIZE=384 N_TRAIN=1000 CORESET_RATIO=0.04 BATCH=4 CHUNK=1024 \
      python miic_detection_metrics.py
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, glob, random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

import patchcore_miic as pc   # reuse backbone, transforms, coreset, data listing

DEVICE = pc.DEVICE
GT_THRESH = 127          # mask binarization
PIX_PCTL = float(os.environ.get("PIX_PCTL", 99.0))   # heatmap binarization percentile (from normals)
MIN_AREA = int(os.environ.get("MIN_AREA", 64))       # ignore tiny predicted blobs (px, at 512)
SMOOTH = 4.0             # gaussian sigma on the upsampled heatmap


def boxes_from_binary(binary, scoremap=None, min_area=1):
    """Connected-component boxes (col,row,w,h[,score]) from a binary 512x512 map."""
    lab, n = ndimage.label(binary)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(xs) < min_area:
            continue
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        box = [int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)]
        if scoremap is not None:
            box.append(float(scoremap[ys, xs].max()))
        out.append(box)
    return out


def iou(a, b):
    ax0, ay0, aw, ah = a[:4]; bx0, by0, bw, bh = b[:4]
    ax1, ay1, bx1, by1 = ax0 + aw, ay0 + ah, bx0 + bw, by0 + bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@torch.no_grad()
def make_model_and_bank():
    model = pc.PatchFeatureExtractor().to(DEVICE)
    cache = f"outputs/memory_bank_{pc.IMG_SIZE}_{pc.N_TRAIN}_{pc.CORESET_RATIO}.npy"
    if os.path.exists(cache):
        mem = np.load(cache)
        memory = torch.from_numpy(mem).float().to(DEVICE).contiguous()
        print(f"Loaded cached memory bank: {memory.shape[0]:,} patches x {memory.shape[1]} dims")
        return model, memory, memory.shape[1]
    normals = pc.list_train_normals(); random.shuffle(normals)
    bank_paths = normals[:pc.N_TRAIN]
    print(f"Building memory bank from {len(bank_paths)} normal images @ {pc.IMG_SIZE}px...")
    train_emb, _ = pc.embed_all(model, bank_paths, "bank")
    C = train_emb.shape[-1]
    train_feats = train_emb.reshape(-1, C).half()
    del train_emb
    keep = pc.greedy_coreset(train_feats, pc.CORESET_RATIO)
    memory = train_feats[keep].float().to(DEVICE).contiguous()
    np.save(cache, memory.cpu().numpy())
    print(f"Memory bank: {memory.shape[0]:,} patches x {C} dims  (cached -> {cache})")
    return model, memory, C


@torch.no_grad()
def anomaly_map(model, memory, C, path):
    x = pc._tf(Image.open(path).convert("RGB")).unsqueeze(0).to(DEVICE)
    emb, (H, W) = model(x)
    q = emb.reshape(-1, C)
    dmin = torch.empty(q.shape[0], device=DEVICE)
    for s in range(0, q.shape[0], pc.CHUNK):
        dmin[s:s+pc.CHUNK] = torch.cdist(q[s:s+pc.CHUNK], memory).min(dim=1).values
    amap = dmin.reshape(1, 1, H, W)
    amap = F.interpolate(amap, size=(512, 512), mode="bilinear", align_corners=False)
    amap = amap[0, 0].cpu().numpy()
    return ndimage.gaussian_filter(amap, SMOOTH)


def average_precision(preds, gts_by_img, iou_thr):
    """preds: list of (img_id, score, box). gts_by_img: {img_id: [boxes]}.
    COCO-style single-class AP (101-point interpolation)."""
    n_gt = sum(len(v) for v in gts_by_img.values())
    if n_gt == 0:
        return 0.0
    matched = {k: np.zeros(len(v), bool) for k, v in gts_by_img.items()}
    order = sorted(range(len(preds)), key=lambda i: -preds[i][1])
    tp = np.zeros(len(preds)); fp = np.zeros(len(preds))
    for rank, idx in enumerate(order):
        img, _, box = preds[idx]
        gts = gts_by_img.get(img, [])
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gts):
            i = iou(box, g)
            if i > best_iou:
                best_iou, best_j = i, j
        if best_iou >= iou_thr and best_j >= 0 and not matched[img][best_j]:
            tp[rank] = 1; matched[img][best_j] = True
        else:
            fp[rank] = 1
    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    rec = tp_c / n_gt
    prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        p = prec[rec >= t].max() if np.any(rec >= t) else 0.0
        ap += p / 101
    return ap


def pr_at_conf(preds, gts_by_img, iou_thr, conf):
    matched = {k: np.zeros(len(v), bool) for k, v in gts_by_img.items()}
    sel = [p for p in preds if p[1] >= conf]
    sel.sort(key=lambda p: -p[1])
    tp = fp = 0
    for img, _, box in sel:
        gts = gts_by_img.get(img, [])
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gts):
            i = iou(box, g)
            if i > best_iou:
                best_iou, best_j = i, j
        if best_iou >= iou_thr and best_j >= 0 and not matched[img][best_j]:
            tp += 1; matched[img][best_j] = True
        else:
            fp += 1
    n_gt = sum(len(v) for v in gts_by_img.values())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / n_gt if n_gt else 0.0
    return prec, rec, tp, fp


def main():
    model, memory, C = make_model_and_bank()
    base = "data/Anomaly_test"
    normal = sorted(glob.glob(base + "/normal_img/*.jpg"))
    abnormal = sorted(glob.glob(base + "/abnormal_img/*.jpg"))

    # ---- ground-truth boxes from masks (abnormal only) ----
    gts_by_img = {}
    for p in abnormal:
        stem = os.path.splitext(os.path.basename(p))[0]
        mpath = f"{base}/abnormal_mask/{stem}_mask.jpg"
        m = np.array(Image.open(mpath).convert("L"))
        gts_by_img[stem] = [b[:4] for b in boxes_from_binary(m > GT_THRESH, min_area=16)]

    # ---- pass 1: pixel threshold from a sample of normal heatmaps ----
    # For mAP we want generous candidate generation: a lower threshold finds more
    # true defects (higher recall); confidence ranking handles precision. T is the
    # PIX_PCTL-percentile over pooled normal-image pixels (default 99.0).
    print("Estimating pixel threshold from normal images...")
    sample = normal[:300]
    pix = []
    for i, p in enumerate(sample):
        a = anomaly_map(model, memory, C, p).ravel()
        pix.append(a[::20])                       # subsample pixels to bound memory
        if (i+1) % 100 == 0: print(f"  norm-sample {i+1}/{len(sample)}", flush=True)
    T = float(np.percentile(np.concatenate(pix), PIX_PCTL))
    print(f"Pixel binarization threshold T = {T:.4f} (PIX_PCTL={PIX_PCTL})")

    # ---- pass 2: predicted boxes for every test image ----
    print("Extracting predicted defect boxes for all test images...")
    preds = []
    all_imgs = [("normal", p) for p in normal] + [("abnormal", p) for p in abnormal]
    for i, (_, p) in enumerate(all_imgs):
        stem = os.path.splitext(os.path.basename(p))[0]
        amap = anomaly_map(model, memory, C, p)
        for box in boxes_from_binary(amap > T, scoremap=amap, min_area=MIN_AREA):
            preds.append((stem, box[4], box[:4]))
        if (i+1) % 200 == 0: print(f"  {i+1}/{len(all_imgs)}", flush=True)

    # ---- metrics ----
    ap50 = average_precision(preds, gts_by_img, 0.5)
    ious = np.arange(0.5, 1.0, 0.05)
    ap5095 = np.mean([average_precision(preds, gts_by_img, t) for t in ious])
    # P/R at the F1-optimal confidence (mirrors YOLO's default reporting)
    confs = sorted(set(p[1] for p in preds))
    best = max(confs, key=lambda c: (lambda pr: 2*pr[0]*pr[1]/(pr[0]+pr[1]) if (pr[0]+pr[1]) else 0)(pr_at_conf(preds, gts_by_img, 0.5, c)))
    prec, rec, tp, fp = pr_at_conf(preds, gts_by_img, 0.5, best)
    f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0

    def hr(): return "+" + "-"*34 + "+" + "-"*12 + "+"
    print("\n" + "="*48)
    print("  MIIC MODEL - DETECTION-STYLE METRICS (defect class)")
    print("="*48)
    print(hr())
    print(f"| {'Metric':<32} | {'Value':>10} |")
    print(hr())
    print(f"| {'Precision':<32} | {prec:>10.3f} |")
    print(f"| {'Recall':<32} | {rec:>10.3f} |")
    print(f"| {'mAP@50':<32} | {ap50:>10.3f} |")
    print(f"| {'mAP@50-95':<32} | {ap5095:>10.3f} |")
    print(f"| {'F1-score':<32} | {f1:>10.3f} |")
    print(hr())
    print(f"\nGT boxes: {sum(len(v) for v in gts_by_img.values())} | "
          f"predicted boxes: {len(preds)} | TP@0.5={tp} FP@0.5={fp} | conf*={best:.3f}")

    import csv
    out = "outputs/detection_metrics.csv"
    try: open(out, "a").close()
    except PermissionError: out = "outputs/detection_metrics_v2.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["metric", "value"])
        for k, v in [("Precision", prec), ("Recall", rec), ("mAP@50", ap50),
                     ("mAP@50-95", ap5095), ("F1", f1)]:
            w.writerow([k, f"{v:.3f}"])
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
