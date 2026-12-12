"""Inference-only dump for ROC/AUC analysis (no training).
Runs the existing final detector (runs_rf/best.pt) on
  (a) the synthetic validation split (236 images), single view 384 px
  (b) all 15 real RF boards, single view 384 px and multi-scale TTA (384+512)
and writes every detection with conf >= 0.001 to outputs/roc_raw.json.
ROC curves / AUC are computed afterwards from this file (see roc_analysis.py).

usage: python paper/roc_dump.py            (from the repository root)"""
import os, sys, csv, json, glob, argparse, numpy as np, torch
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--base-dir", default=".", help="repository root (default: current dir)")
ap.add_argument("--weights", default=None, help="detector checkpoint (default: runs_rf/best.pt, else models/best.pt)")
ap.add_argument("--real-dir", default=None, help="folder of real RF board photos (default: <base-dir>/RF_Test)")
ap.add_argument("--out", default=None, help="output JSON (default: <base-dir>/outputs/roc_raw.json)")
ap.add_argument("--conf", type=float, default=0.001, help="minimum confidence to keep (default 0.001)")
args = ap.parse_args()
B = os.path.abspath(args.base_dir)
REAL = args.real_dir or os.path.join(B, "RF_Test")
OUTF = args.out or os.path.join(B, "outputs", "roc_raw.json")
sys.path.insert(0, os.path.join(B, "src"))
import yolov8_torch as y  # model definition, dataset path (y.DS), classes, infer()

WEIGHTS = args.weights or y.default_weights()
m = y.YOLOv8().to(y.DEVICE)
m.load_state_dict(torch.load(WEIGHTS, map_location=y.DEVICE)); m.eval()
CONF = args.conf

@torch.no_grad()
def run(im, S, flip=False):
    W, H = im.size
    im2 = im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im
    x = torch.from_numpy(np.array(im2.resize((S, S)))).permute(2, 0, 1).float().div(255).unsqueeze(0).to(y.DEVICE)
    out = []
    for ci, sc, x1, y1, x2, y2 in y.infer(m, x, conf=CONF, iou=0.45)[0]:
        sx, sy = W / S, H / S
        bx1, bx2 = x1 * sx, x2 * sx
        if flip: bx1, bx2 = W - x2 * sx, W - x1 * sx
        out.append([ci, round(sc, 5), round(bx1 / W, 5), round(y1 * sy / H, 5), round(bx2 / W, 5), round(y2 * sy / H, 5)])
    return out

res = {"classes": y.CLASSES, "synthetic_val": {}, "real": {}}
rows = [r for r in csv.DictReader(open(os.path.join(y.DS, "annotations.csv"))) if r["split"] == "val"]
print(f"synthetic val: {len(rows)} images", flush=True)
for i, r in enumerate(rows):
    fp = r["filepath"]
    im = Image.open(os.path.join(y.DS, fp)).convert("RGB")
    lp = os.path.join(y.DS, "labels", os.path.splitext(os.path.basename(fp))[0] + ".txt")
    gt = [list(map(float, l.split())) for l in open(lp)] if os.path.exists(lp) else []
    res["synthetic_val"][fp] = {"label": r["label"], "gt": gt, "det384": run(im, 384)}
    if (i + 1) % 40 == 0: print(f"  {i+1}/{len(rows)}", flush=True)

for f in sorted(glob.glob(os.path.join(REAL, "*.jpeg"))):
    name = os.path.splitext(os.path.basename(f))[0]
    im = Image.open(f).convert("RGB")
    res["real"][name] = {"size": im.size, "det384": run(im, 384), "det512": run(im, 512),
                         "det384_flip": run(im, 384, True), "det512_flip": run(im, 512, True)}
    print("  real", name, flush=True)

os.makedirs(os.path.dirname(OUTF) or ".", exist_ok=True)
json.dump(res, open(OUTF, "w"))
print("saved", OUTF)
