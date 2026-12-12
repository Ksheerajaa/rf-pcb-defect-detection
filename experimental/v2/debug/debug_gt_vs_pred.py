"""
Debug script: compare GT boxes from eval_kfold.load_gt() vs raw model predictions
to isolate whether the failure is in GT loading, prediction generation, or matching.
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os
import csv
import torch
import numpy as np
from PIL import Image
import yolov8_torch as y8

# Setup
ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset_v2")
CLASSES = open(os.path.join(DS, "classes.txt")).read().split()
NC = len(CLASSES)

# Load model
y8.NC = NC
model = y8.YOLOv8(nc=NC).to('cuda')
model.load_state_dict(torch.load('runs_rf_v2/fold0/best.pt', map_location='cuda'))
model.eval()

# Replicate eval_kfold.load_gt() exactly
def load_gt(fp, imgsz=512):
    lp = os.path.splitext(os.path.join(DS, fp).replace("images/normal", "labels")
                           .replace("images/defective", "labels"))[0] + ".txt"
    g = []
    if os.path.exists(lp):
        src_w, src_h = Image.open(os.path.join(DS, fp)).size
        for ln in open(lp):
            if not ln.strip():
                continue
            c, cx, cy, w, h = map(float, ln.split())
            x1 = (cx - w / 2) * src_w
            y1 = (cy - h / 2) * src_h
            x2 = (cx + w / 2) * src_w
            y2 = (cy + h / 2) * src_h
            g.append([int(c), x1 * imgsz / src_w, y1 * imgsz / src_h,
                      x2 * imgsz / src_w, y2 * imgsz / src_h])
    return g

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0

# Test on a real val image with actual defects
ann_csv = os.path.join(DS, f"annotations_fold0.csv")
val_images = [r["filepath"] for r in csv.DictReader(open(ann_csv)) if r["split"] == "val"]

# Prefer defective images that actually have labels
test_fp = None
for fp in val_images:
    if "defective" in fp:
        lp = os.path.splitext(os.path.join(DS, fp).replace("images/defective", "labels"))[0] + ".txt"
        if os.path.exists(lp) and os.path.getsize(lp) > 0:
            test_fp = fp
            break

if not test_fp:
    # Fallback to first defective image
    for fp in val_images:
        if "defective" in fp:
            test_fp = fp
            break

if not test_fp:
    test_fp = val_images[0]

print(f"\n=== Testing: {test_fp} ===")

# Load and infer
imgsz = 512
img = Image.open(os.path.join(DS, test_fp)).convert('RGB').resize((imgsz, imgsz))
x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(255).unsqueeze(0).to('cuda')
with torch.no_grad():
    dets = y8.infer(model, x, conf=0.01, iou=0.45)[0]  # Lower threshold to see all predictions

# Load GT via eval_kfold's method
gts = load_gt(test_fp, imgsz=imgsz)

print(f"\n--- Ground Truth (eval_kfold.load_gt): {len(gts)} boxes ---")
for i, g in enumerate(gts):
    c, x1, y1, x2, y2 = g
    w, h = x2 - x1, y2 - y1
    print(f"  GT[{i}] class={CLASSES[c]:<20} box=[{x1:>7.1f}, {y1:>7.1f}, {x2:>7.1f}, {y2:>7.1f}] w={w:.1f} h={h:.1f}")

print(f"\n--- Predictions (infer @ conf=0.05): {len(dets)} boxes ---")
for i, d in enumerate(dets[:20]):
    c, sc, x1, y1, x2, y2 = d
    w, h = x2 - x1, y2 - y1
    print(f"  Det[{i}] class={CLASSES[int(c)]:<20} conf={sc:.4f} box=[{x1:>7.1f}, {y1:>7.1f}, {x2:>7.1f}, {y2:>7.1f}] w={w:.1f} h={h:.1f}")

print(f"\n--- IoU Matching (best IoU per GT) ---")
for gi, g in enumerate(gts):
    gc, gx1, gy1, gx2, gy2 = g
    best_iou = 0.0
    best_det_idx = -1
    for di, d in enumerate(dets):
        dc, dsc, dx1, dy1, dx2, dy2 = d
        if int(dc) != gc:
            continue
        iou_val = iou([gx1, gy1, gx2, gy2], [dx1, dy1, dx2, dy2])
        if iou_val > best_iou:
            best_iou = iou_val
            best_det_idx = di
    if best_det_idx >= 0:
        d = dets[best_det_idx]
        dc, dsc, dx1, dy1, dx2, dy2 = d
        print(f"  GT[{gi}] ({CLASSES[gc]}) -> Det[{best_det_idx}] (conf={dsc:.4f}) IoU={best_iou:.4f}")
    else:
        print(f"  GT[{gi}] ({CLASSES[gc]}) -> NO MATCH (class not in predictions above conf 0.05)")
