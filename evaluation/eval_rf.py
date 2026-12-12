"""Evaluate the trained pure-torch YOLOv8 on the RF val split: per-class
Precision/Recall/mAP@50/mAP@50-95 (COCO-style) + a prediction-vs-GT montage."""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, csv, glob, numpy as np, torch
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import yolov8_torch as y

IMGSZ = 384; CONF_PR = 0.25
m = y.YOLOv8().to(y.DEVICE); m.load_state_dict(torch.load(y.default_weights(), map_location=y.DEVICE)); m.eval()
DS = y.DS; CLS = y.CLASSES

def load_gt(fp):
    lp = os.path.splitext(os.path.join(DS, fp).replace("images/normal", "labels").replace("images/defective", "labels"))[0] + ".txt"
    g = []
    if os.path.exists(lp):
        for ln in open(lp):
            c, cx, cy, w, h = map(float, ln.split())
            g.append([int(c), (cx-w/2)*IMGSZ, (cy-h/2)*IMGSZ, (cx+w/2)*IMGSZ, (cy+h/2)*IMGSZ])
    return g

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0

# gather predictions + GT over val split
val = [r["filepath"] for r in csv.DictReader(open(os.path.join(DS, "annotations.csv"))) if r["split"] == "val"]
preds = {c: [] for c in range(y.NC)}; gts = {c: {} for c in range(y.NC)}; ngt = {c: 0 for c in range(y.NC)}
print(f"evaluating {len(val)} val images...")
for i, fp in enumerate(val):
    im = Image.open(os.path.join(DS, fp)).convert("RGB").resize((IMGSZ, IMGSZ))
    x = torch.from_numpy(np.array(im)).permute(2,0,1).float().div(255).unsqueeze(0).to(y.DEVICE)
    with torch.no_grad():
        dets = y.infer(m, x, conf=0.05, iou=0.45)[0]
    if (i + 1) % 40 == 0: print(f"  scored {i+1}/{len(val)}", flush=True)
    g = load_gt(fp)
    for c in range(y.NC):
        gboxes = [gg[1:] for gg in g if gg[0] == c]
        gts[c][fp] = np.zeros(len(gboxes), bool); ngt[c] += len(gboxes)
        gts[c][fp+"_boxes"] = gboxes
    for ci, sc, x1, y1, x2, y2 in dets:
        preds[ci].append((fp, sc, [x1, y1, x2, y2]))

def ap_at(c, thr):
    P = sorted(preds[c], key=lambda z: -z[1]); matched = {k: v.copy() for k, v in gts[c].items() if not k.endswith("_boxes")}
    tp = np.zeros(len(P)); fp = np.zeros(len(P))
    for i, (fpath, sc, box) in enumerate(P):
        gb = gts[c].get(fpath+"_boxes", []); best, bj = thr, -1
        for j, gg in enumerate(gb):
            v = iou(box, gg)
            if v >= best and not matched[fpath][j]: best, bj = v, j
        if bj >= 0: tp[i] = 1; matched[fpath][bj] = True
        else: fp[i] = 1
    if ngt[c] == 0: return 0.0, 0.0, 0.0
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    rec = tpc/ngt[c]; prec = tpc/np.maximum(tpc+fpc, 1e-9)
    ap = sum((prec[rec >= t].max() if np.any(rec >= t) else 0) for t in np.linspace(0,1,101))/101
    # P/R at CONF_PR
    sel = [z for z in P if z[1] >= CONF_PR]
    return ap, prec, rec

def pr_at_conf(c, thr=0.5):
    matched = {k: np.zeros(len(v), bool) for k, v in gts[c].items() if k.endswith("_boxes") for v in [gts[c][k]]}
    mm = {fp: np.zeros(len(gts[c][fp+"_boxes"]), bool) for fp in val}
    tp = fp = 0
    for fpath, sc, box in sorted([z for z in preds[c] if z[1] >= CONF_PR], key=lambda z: -z[1]):
        gb = gts[c].get(fpath+"_boxes", []); best, bj = thr, -1
        for j, gg in enumerate(gb):
            v = iou(box, gg)
            if v >= best and not mm[fpath][j]: best, bj = v, j
        if bj >= 0: tp += 1; mm[fpath][bj] = True
        else: fp += 1
    prec = tp/(tp+fp) if tp+fp else 0; rec = tp/ngt[c] if ngt[c] else 0
    return prec, rec

ious = np.arange(0.5, 1.0, 0.05)
print("\n" + "="*78)
print("  RF-PCB YOLOv8 (pure torch) — VALIDATION RESULTS")
print("="*78)
print(f"{'Class':<18}{'Images':>8}{'GT':>7}{'Prec':>9}{'Recall':>9}{'mAP@50':>9}{'mAP@50-95':>11}")
print("-"*78)
mp = mr = m50 = m5095 = 0
for c in range(y.NC):
    ap50, _, _ = ap_at(c, 0.5)
    ap5095 = np.mean([ap_at(c, t)[0] for t in ious])
    pr, rc = pr_at_conf(c)
    nimg = len(set(fp for fp in val if gts[c].get(fp+"_boxes")))
    print(f"{CLS[c]:<18}{nimg:>8}{ngt[c]:>7}{pr:>9.3f}{rc:>9.3f}{ap50:>9.3f}{ap5095:>11.3f}")
    mp += pr; mr += rc; m50 += ap50; m5095 += ap5095
nc = y.NC
print("-"*78)
print(f"{'all':<18}{len(val):>8}{sum(ngt.values()):>7}{mp/nc:>9.3f}{mr/nc:>9.3f}{m50/nc:>9.3f}{m5095/nc:>11.3f}")
print("="*78)

# ---- class-agnostic diagnostic: localization quality regardless of class ----
allp = sorted([(fp, sc, b) for c in range(y.NC) for (fp, sc, b) in preds[c]], key=lambda z: -z[1])
allg = {fp: [gg[1:] for gg in load_gt(fp)] for fp in val}
totg = sum(len(v) for v in allg.values())
def ca_ap(thr):
    mm = {fp: np.zeros(len(allg[fp]), bool) for fp in val}
    tp = np.zeros(len(allp)); fp_ = np.zeros(len(allp))
    for i, (fpath, sc, box) in enumerate(allp):
        best, bj = thr, -1
        for j, gg in enumerate(allg[fpath]):
            v = iou(box, gg)
            if v >= best and not mm[fpath][j]: best, bj = v, j
        if bj >= 0: tp[i] = 1; mm[fpath][bj] = True
        else: fp_[i] = 1
    tpc, fpc = np.cumsum(tp), np.cumsum(fp_); rec = tpc/totg; prec = tpc/np.maximum(tpc+fpc, 1e-9)
    return sum((prec[rec >= t].max() if np.any(rec >= t) else 0) for t in np.linspace(0,1,101))/101, rec[-1] if len(rec) else 0
ca50, ca_rec = ca_ap(0.5)
# localization recall: GT boxes with ANY pred (>=0.25) overlapping IoU>=0.5
hi = sorted([z for z in allp if z[1] >= 0.25], key=lambda z: -z[1])
mm = {fp: np.zeros(len(allg[fp]), bool) for fp in val}
for fpath, sc, box in hi:
    for j, gg in enumerate(allg[fpath]):
        if iou(box, gg) >= 0.5 and not mm[fpath][j]: mm[fpath][j] = True; break
loc_rec = sum(int(v.sum()) for v in mm.values()) / max(totg, 1)
print(f"\nCLASS-AGNOSTIC (localization only):  mAP@50 {ca50:.3f}   recall@0.25 {loc_rec:.3f}")
print(f"  -> gap vs per-class mAP@50 ({m50/nc:.3f}) = how much is CLASS CONFUSION vs missed detection")

# save metrics csv
with open("runs_rf/val_metrics.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["class", "GT", "precision", "recall", "mAP50", "mAP50_95"])
    for c in range(y.NC):
        ap50 = ap_at(c, 0.5)[0]; ap5095 = np.mean([ap_at(c, t)[0] for t in ious]); pr, rc = pr_at_conf(c)
        w.writerow([CLS[c], ngt[c], f"{pr:.3f}", f"{rc:.3f}", f"{ap50:.3f}", f"{ap5095:.3f}"])
    w.writerow(["all", sum(ngt.values()), f"{mp/nc:.3f}", f"{mr/nc:.3f}", f"{m50/nc:.3f}", f"{m5095/nc:.3f}"])
print("saved runs_rf/val_metrics.csv")

# montage: prediction (red) vs GT (green) on 8 val defective images
import random; random.seed(7)
sel = random.sample([fp for fp in val if "defective" in fp], 8)
fig, ax = plt.subplots(2, 4, figsize=(20, 10)); ax = ax.ravel()
for j, fp in enumerate(sel):
    im = Image.open(os.path.join(DS, fp)).convert("RGB").resize((IMGSZ, IMGSZ))
    x = torch.from_numpy(np.array(im)).permute(2,0,1).float().div(255).unsqueeze(0).to(y.DEVICE)
    dets = y.infer(m, x, conf=0.25, iou=0.45)[0]
    ax[j].imshow(im)
    for gg in load_gt(fp):
        ax[j].add_patch(plt.Rectangle((gg[1], gg[2]), gg[3]-gg[1], gg[4]-gg[2], ec="lime", fc="none", lw=2.5, ls="--"))
    for ci, sc, x1, y1, x2, y2 in dets:
        ax[j].add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1, ec="red", fc="none", lw=2))
        ax[j].text(x1, y1-3, f"{CLS[ci]} {sc:.2f}", color="red", fontsize=8)
    ax[j].set_title(os.path.basename(fp), fontsize=9); ax[j].axis("off")
fig.suptitle("RF-PCB YOLOv8 (pure torch): prediction (red) vs ground truth (green dashed)", fontsize=14)
plt.tight_layout(); plt.savefig("runs_rf/val_predictions.png", dpi=85, bbox_inches="tight")
print("saved runs_rf/val_predictions.png")
