"""
Performance graphs for the final RF-PCB YOLOv8 model (runs_rf/best.pt).

Mirrors the MIIC 2x3 panel layout but uses detection-appropriate metrics:
  - synthetic-val PR curve (all classes)
  - per-class mAP@50 bar chart
  - real held-out confidence distribution (TP vs FP, multi-scale TTA)
  - real held-out P/R/F1 vs confidence threshold (TTA 384+512 — final method)
  - synthetic mAP@50 engineering progression (from project documentation)
  - mAP@50 vs IoU threshold (synthetic val)
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, csv, json, re, glob, numpy as np, torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import yolov8_torch as y

IMGSZ = 384
WEIGHTS = y.default_weights()
OUT_PANEL = "outputs/rf_performance_curves.png"
OUT_CM = "outputs/rf_confusion_matrix.png"
HOLDOUT = {"RF4", "RF7", "RF8", "RF11"}
TRAIN_LOG = "runs_rf_train.log"
LABELS = json.load(open("outputs/rf_real_labels.json"))

ACC = "#1f4e79"; BLUE = "#2e75b6"; ORANGE = "#ed7d31"; GREEN = "#548235"
SOL = y.CLASSES.index("solder_defect")

m = y.YOLOv8().to(y.DEVICE)
m.load_state_dict(torch.load(WEIGHTS, map_location=y.DEVICE))
m.eval()
DS = y.DS; CLS = y.CLASSES; NC = y.NC


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def load_gt(fp):
    lp = os.path.splitext(os.path.join(DS, fp).replace("images/normal", "labels")
                           .replace("images/defective", "labels"))[0] + ".txt"
    g = []
    if os.path.exists(lp):
        for ln in open(lp):
            c, cx, cy, w, h = map(float, ln.split())
            g.append([int(c), (cx - w / 2) * IMGSZ, (cy - h / 2) * IMGSZ,
                      (cx + w / 2) * IMGSZ, (cy + h / 2) * IMGSZ])
    return g


def nms(dets, thr=0.5):
    dets = sorted(dets, key=lambda d: -d[0])
    keep = []
    for sc, b in dets:
        if all(iou(b, kb) < thr for _, kb in keep):
            keep.append((sc, b))
    return keep


@torch.no_grad()
def detect_tta(im, scales=(384, 512), flips=(False,), conf=0.05):
    W, H = im.size
    out = []
    for S in scales:
        for fl in flips:
            im2 = im.transpose(Image.FLIP_LEFT_RIGHT) if fl else im
            x = torch.from_numpy(np.array(im2.resize((S, S)))).permute(2, 0, 1).float().div(255)
            x = x.unsqueeze(0).to(y.DEVICE)
            for ci, sc, x1, y1, x2, y2 in y.infer(m, x, conf=conf, iou=0.45)[0]:
                sx, sy = W / S, H / S
                bx1, bx2 = x1 * sx, x2 * sx
                if fl:
                    bx1, bx2 = W - x2 * sx, W - x1 * sx
                out.append((ci, sc, [bx1, y1 * sy, bx2, y2 * sy]))
    return out


# ---- synthetic val: gather predictions ----
val = [r["filepath"] for r in csv.DictReader(open(os.path.join(DS, "annotations.csv")))
       if r["split"] == "val"]
preds = {c: [] for c in range(NC)}
gts = {c: {} for c in range(NC)}
ngt = {c: 0 for c in range(NC)}
print(f"scoring {len(val)} synthetic val images...")
for i, fp in enumerate(val):
    im = Image.open(os.path.join(DS, fp)).convert("RGB").resize((IMGSZ, IMGSZ))
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(y.DEVICE)
    dets = y.infer(m, x, conf=0.05, iou=0.45)[0]
    if (i + 1) % 40 == 0:
        print(f"  {i + 1}/{len(val)}", flush=True)
    g = load_gt(fp)
    for c in range(NC):
        gboxes = [gg[1:] for gg in g if gg[0] == c]
        gts[c][fp] = np.zeros(len(gboxes), bool)
        gts[c][fp + "_boxes"] = gboxes
        ngt[c] += len(gboxes)
    for ci, sc, x1, y1, x2, y2 in dets:
        preds[ci].append((fp, sc, [x1, y1, x2, y2]))


def ap_curve(c, thr):
    P = sorted(preds[c], key=lambda z: -z[1])
    matched = {k: v.copy() for k, v in gts[c].items() if not k.endswith("_boxes")}
    tp = np.zeros(len(P))
    fp = np.zeros(len(P))
    for i, (fpath, sc, box) in enumerate(P):
        gb = gts[c].get(fpath + "_boxes", [])
        best, bj = thr, -1
        for j, gg in enumerate(gb):
            v = iou(box, gg)
            if v >= best and not matched[fpath][j]:
                best, bj = v, j
        if bj >= 0:
            tp[i] = 1
            matched[fpath][bj] = True
        else:
            fp[i] = 1
    if ngt[c] == 0:
        return 0.0, np.array([0.0]), np.array([1.0])
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    rec = tpc / ngt[c]
    prec = tpc / np.maximum(tpc + fpc, 1e-9)
    ap = sum((prec[rec >= t].max() if np.any(rec >= t) else 0)
             for t in np.linspace(0, 1, 101)) / 101
    return ap, prec, rec


# overall class-agnostic PR
allp = sorted([(fp, sc, b) for c in range(NC) for (fp, sc, b) in preds[c]], key=lambda z: -z[1])
allg = {fp: [gg[1:] for gg in load_gt(fp)] for fp in val}
totg = sum(len(v) for v in allg.values())
mm = {fp: np.zeros(len(allg[fp]), bool) for fp in val}
tp = np.zeros(len(allp))
fp_ = np.zeros(len(allp))
for i, (fpath, sc, box) in enumerate(allp):
    best, bj = 0.5, -1
    for j, gg in enumerate(allg[fpath]):
        v = iou(box, gg)
        if v >= best and not mm[fpath][j]:
            best, bj = v, j
    if bj >= 0:
        tp[i] = 1
        mm[fpath][bj] = True
    else:
        fp_[i] = 1
tpc, fpc = np.cumsum(tp), np.cumsum(fp_)
rec_all = tpc / max(totg, 1)
prec_all = tpc / np.maximum(tpc + fpc, 1e-9)
map50_all = sum((prec_all[rec_all >= t].max() if np.any(rec_all >= t) else 0)
                for t in np.linspace(0, 1, 101)) / 101

per_class_ap50 = [ap_curve(c, 0.5)[0] for c in range(NC)]

# mAP vs IoU
ious = np.arange(0.5, 1.0, 0.05)
map_vs_iou = []
for thr in ious:
    aps = [ap_curve(c, thr)[0] for c in range(NC)]
    map_vs_iou.append(np.mean(aps))

# ---- real held-out TTA (final method: 384+512) ----
print("scoring real held-out boards (TTA 384+512)...")
raw_dets = {}
for name in sorted(HOLDOUT):
    im = Image.open(f"RF_Test/{name}.jpeg").convert("RGB")
    raw_dets[name] = detect_tta(im, scales=(384, 512), flips=(False,), conf=0.05)

# label TP/FP per detection (solder class only, region-hit)
tp_scores, fp_scores = [], []
for name in HOLDOUT:
    im = Image.open(f"RF_Test/{name}.jpeg")
    W, H = im.size
    gts_r = [[x1 * W, y1 * H, x2 * W, y2 * H] for (x1, y1, x2, y2) in LABELS[name]]
    dets = [(sc, b) for (ci, sc, b) in raw_dets[name] if ci == SOL]
    dets = nms(dets, 0.5)
    matched = [False] * len(gts_r)
    for sc, pb in dets:
        cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
        hit = -1
        for j, g in enumerate(gts_r):
            if not matched[j] and g[0] <= cx <= g[2] and g[1] <= cy <= g[3]:
                hit = j
                break
        if hit >= 0:
            matched[hit] = True
            tp_scores.append(sc)
        else:
            fp_scores.append(sc)

conf_grid = np.linspace(0.05, 0.55, 51)
P_r, R_r, F_r = [], [], []
for c in conf_grid:
    TP = FP = FN = 0
    for name in HOLDOUT:
        im = Image.open(f"RF_Test/{name}.jpeg")
        W, H = im.size
        gts_r = [[x1 * W, y1 * H, x2 * W, y2 * H] for (x1, y1, x2, y2) in LABELS[name]]
        dets = nms([(sc, b) for (ci, sc, b) in raw_dets[name] if ci == SOL and sc >= c], 0.5)
        matched = [False] * len(gts_r)
        for sc, pb in dets:
            cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
            hit = -1
            for j, g in enumerate(gts_r):
                if not matched[j] and g[0] <= cx <= g[2] and g[1] <= cy <= g[3]:
                    hit = j
                    break
            if hit >= 0:
                matched[hit] = True
                TP += 1
            else:
                FP += 1
        FN += matched.count(False)
    p = TP / (TP + FP) if TP + FP else 0
    r = TP / (TP + FN) if TP + FN else 0
    f = 2 * p * r / (p + r) if p + r else 0
    P_r.append(p)
    R_r.append(r)
    F_r.append(f)
P_r, R_r, F_r = map(np.array, (P_r, R_r, F_r))
best_i = int(np.argmax(F_r))
best_conf = conf_grid[best_i]

# training val_loss from log
epochs, val_loss = [], []
if os.path.exists(TRAIN_LOG):
    for ln in open(TRAIN_LOG):
        m_ = re.search(r"ep(\d+)/\d+ .* val_loss ([\d.]+)", ln)
        if m_:
            epochs.append(int(m_[1]))
            val_loss.append(float(m_[2]))

# ---- normalized per-class recall matrix (predicted class x true class @ IoU 0.5) ----
cm = np.zeros((NC, NC))
for fp in val:
    g = load_gt(fp)
    im = Image.open(os.path.join(DS, fp)).convert("RGB").resize((IMGSZ, IMGSZ))
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(y.DEVICE)
    dets = y.infer(m, x, conf=0.25, iou=0.45)[0]
    used = [False] * len(g)
    for ci, sc, x1, y1, x2, y2 in sorted(dets, key=lambda d: -d[1]):
        box = [x1, y1, x2, y2]
        best, bj, tc = 0.5, -1, -1
        for j, (gc, *gb) in enumerate(g):
            if used[j]:
                continue
            v = iou(box, gb)
            if v >= best:
                best, bj, tc = v, j, gc
        if bj >= 0:
            used[bj] = True
            cm[ci, tc] += 1
cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-9)

fig, ax = plt.subplots(figsize=(5.2, 4.6))
imshow = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(NC))
ax.set_yticks(range(NC))
short = [c.replace("_", "\n") for c in CLS]
ax.set_xticklabels(short, fontsize=7, rotation=45, ha="right")
ax.set_yticklabels(short, fontsize=7)
ax.set_xlabel("True class")
ax.set_ylabel("Predicted class")
ax.set_title("RF YOLOv8 — Normalized Class Confusion (IoU≥0.5)", fontsize=10)
for i in range(NC):
    for j in range(NC):
        if cmn[i, j] > 0.01:
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=6)
fig.colorbar(imshow, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(OUT_CM, dpi=130)
plt.close()
print(f"wrote {OUT_CM}")

# ---- 2x3 performance panel ----
fig, ax = plt.subplots(2, 3, figsize=(15, 9))

# PR curve (synthetic, all classes)
ax[0, 0].plot(rec_all, prec_all, color=GREEN, lw=2, label=f"mAP@50 = {map50_all:.3f}")
ax[0, 0].set_xlabel("Recall")
ax[0, 0].set_ylabel("Precision")
ax[0, 0].set_title("Synthetic Val — Precision-Recall (all classes)")
ax[0, 0].legend(loc="lower left")
ax[0, 0].grid(alpha=0.3)
ax[0, 0].set_xlim(0, 1)
ax[0, 0].set_ylim(0, 1)

# per-class mAP@50
colors = plt.cm.tab10(np.linspace(0, 1, NC))
bars = ax[0, 1].bar(range(NC), per_class_ap50, color=colors, edgecolor="white")
ax[0, 1].axhline(map50_all, color=ACC, ls="--", lw=1.5, label=f"mean = {map50_all:.3f}")
ax[0, 1].set_xticks(range(NC))
ax[0, 1].set_xticklabels([c.replace("_", "\n") for c in CLS], fontsize=7)
ax[0, 1].set_ylabel("mAP@50")
ax[0, 1].set_title("Per-Class mAP@50 (Synthetic Val)")
ax[0, 1].legend(fontsize=8)
ax[0, 1].grid(axis="y", alpha=0.3)
for b, v in zip(bars, per_class_ap50):
    ax[0, 1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7)

# confidence distribution (real held-out, solder, TTA)
if tp_scores:
    ax[0, 2].hist(tp_scores, bins=20, alpha=0.65, color=GREEN, label="TP (region hit)", density=True)
if fp_scores:
    ax[0, 2].hist(fp_scores, bins=20, alpha=0.65, color=ORANGE, label="FP", density=True)
ax[0, 2].axvline(best_conf, color="red", ls="--", lw=1.5, label=f"best conf = {best_conf:.2f}")
ax[0, 2].set_xlabel("Detection confidence")
ax[0, 2].set_ylabel("Density")
ax[0, 2].set_title("Real Held-Out — Solder Confidence (TTA 384+512)")
ax[0, 2].legend(fontsize=8)
ax[0, 2].grid(alpha=0.3)

# P/R/F1 vs confidence (real held-out TTA)
ax[1, 0].plot(conf_grid, P_r, color=BLUE, lw=2, label="Precision")
ax[1, 0].plot(conf_grid, R_r, color=ORANGE, lw=2, label="Recall")
ax[1, 0].plot(conf_grid, F_r, color=GREEN, lw=2, label="F1")
ax[1, 0].axvline(best_conf, color="red", ls="--", lw=1.2)
ax[1, 0].set_xlabel("Confidence threshold")
ax[1, 0].set_ylabel("Score")
ax[1, 0].set_title(f"Real Held-Out — P/R/F1 vs Threshold (F1={F_r[best_i]:.3f})")
ax[1, 0].legend(fontsize=8)
ax[1, 0].grid(alpha=0.3)

# mAP engineering progression (from documentation)
stages = ["6-cl\nambiguous", "+ shapes", "+ colours", "7-cl\nunified",
          "ResNet34\n+ photo", "Final\nResNet18\n+ flip"]
maps = [0.188, 0.44, 0.67, 0.468, 0.531, 0.506]
ax[1, 1].plot(range(len(stages)), maps, "-o", color=ACC, lw=2, markersize=8)
for x, v in enumerate(maps):
    ax[1, 1].annotate(f"{v:.3f}", (x, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
ax[1, 1].set_xticks(range(len(stages)))
ax[1, 1].set_xticklabels(stages, fontsize=7)
ax[1, 1].set_ylabel("Synthetic mAP@50")
ax[1, 1].set_title("Dataset / Model Engineering Progression")
ax[1, 1].grid(alpha=0.3)

# mAP vs IoU OR val_loss — prefer both in one: mAP vs IoU
ax[1, 2].plot(ious, map_vs_iou, "-o", color=BLUE, lw=2, markersize=7,
              label=f"mAP@50 = {map_vs_iou[0]:.3f}")
ax[1, 2].set_xlabel("IoU threshold")
ax[1, 2].set_ylabel("Mean mAP")
ax[1, 2].set_title("mAP vs IoU Threshold (Synthetic Val)")
ax[1, 2].legend(loc="lower left", fontsize=8)
ax[1, 2].grid(alpha=0.3)

fig.suptitle("RF-PCB YOLOv8 (best.pt) — ResNet18, 7-class, flip-aug, TTA 384+512",
             fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(OUT_PANEL, dpi=130, bbox_inches="tight")
plt.close()
print(f"wrote {OUT_PANEL}")
print(f"synthetic mAP@50={map50_all:.4f}  real TTA F1={F_r[best_i]:.4f} @ conf={best_conf:.2f}")
