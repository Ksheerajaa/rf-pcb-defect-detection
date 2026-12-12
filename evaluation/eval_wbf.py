"""Weighted Box Fusion over TTA views (multi-scale + hflip) vs NMS, on held-out boards."""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import json, os, numpy as np, torch
from PIL import Image
import yolov8_torch as y
HOLDOUT = ["RF4", "RF7", "RF8", "RF11"]; SOL = y.CLASSES.index("solder_defect")
labels = json.load(open("outputs/rf_real_labels.json"))
m = y.YOLOv8().to(y.DEVICE); m.load_state_dict(torch.load(y.default_weights(), map_location=y.DEVICE)); m.eval()

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2-ix1)*max(0, iy2-iy1); ua = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua > 0 else 0

def nms(dets, thr=0.5):
    dets = sorted(dets, key=lambda d: -d[0]); keep = []
    for sc, b in dets:
        if all(iou(b, kb) < thr for _, kb in keep): keep.append((sc, b))
    return keep

def wbf(dets, iou_thr, num_views):
    dets = sorted(dets, key=lambda d: -d[0]); clusters = []
    for sc, b in dets:
        placed = False
        for cl in clusters:
            ws = sum(s for s, _ in cl); fb = [sum(s*bb[k] for s, bb in cl)/ws for k in range(4)]
            if iou(b, fb) > iou_thr: cl.append((sc, b)); placed = True; break
        if not placed: clusters.append([(sc, b)])
    out = []
    for cl in clusters:
        ws = sum(s for s, _ in cl); box = [sum(s*bb[k] for s, bb in cl)/ws for k in range(4)]
        out.append((min(1.0, ws/num_views), box))
    return out

@torch.no_grad()
def detect(im, scales, flips, conf=0.03):
    W, H = im.size; out = []
    for S in scales:
        for fl in flips:
            im2 = im.transpose(Image.FLIP_LEFT_RIGHT) if fl else im
            x = torch.from_numpy(np.array(im2.resize((S, S)))).permute(2,0,1).float().div(255).unsqueeze(0).to(y.DEVICE)
            for ci, sc, x1, y1, x2, y2 in y.infer(m, x, conf=conf, iou=0.45)[0]:
                if ci != SOL: continue
                sx, sy = W/S, H/S; bx1, bx2 = x1*sx, x2*sx
                if fl: bx1, bx2 = W-x2*sx, W-x1*sx
                out.append((sc, [bx1, y1*sy, bx2, y2*sy]))
    return out

def evaluate(fuse, scales, flips, conf):
    nv = len(scales)*len(flips); TP = FP = FN = 0
    for name in HOLDOUT:
        im = Image.open(f"RF_Test/{name}.jpeg").convert("RGB"); W, H = im.size
        raw = detect(im, scales, flips)
        fused = wbf(raw, 0.5, nv) if fuse == "wbf" else nms(raw)
        dets = [(sc, b) for sc, b in fused if sc >= conf]
        gts = [[x1*W, y1*H, x2*W, y2*H] for (x1, y1, x2, y2) in labels[name]]; matched = [False]*len(gts)
        for sc, pb in sorted(dets, key=lambda d: -d[0]):
            cx, cy = (pb[0]+pb[2])/2, (pb[1]+pb[3])/2; hit = -1
            for j, g in enumerate(gts):
                if not matched[j] and g[0] <= cx <= g[2] and g[1] <= cy <= g[3]: hit = j; break
            if hit >= 0: matched[hit] = True; TP += 1
            else: FP += 1
        FN += matched.count(False)
    P = TP/(TP+FP) if TP+FP else 0; R = TP/(TP+FN) if TP+FN else 0; F1 = 2*P*R/(P+R) if P+R else 0
    return P, R, F1

for label, fuse, sc, fl in [("NMS  384+512", "nms", [384,512], [False]),
                            ("WBF  384+512", "wbf", [384,512], [False]),
                            ("WBF  384+512+flip", "wbf", [384,512], [False,True]),
                            ("WBF  320+384+512+flip", "wbf", [320,384,512], [False,True])]:
    best = max([evaluate(fuse, sc, fl, c)+(c,) for c in np.arange(0.05, 0.6, 0.05)], key=lambda z: z[2])
    print(f"{label:<24} best F1={best[2]:.3f}  (P={best[0]:.3f} R={best[1]:.3f} @conf{best[3]:.2f})")
