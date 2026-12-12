"""Evaluate the unified 7-class model on real boards. Report held-out boards
(RF4,RF7,RF8,RF11 — never trained on) separately from the full set."""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import json, glob, os, numpy as np, torch
from PIL import Image
import yolov8_torch as y
IMGSZ = 384
HOLDOUT = {"RF4","RF7","RF8","RF11"}
labels = json.load(open("outputs/rf_real_labels.json"))
m = y.YOLOv8().to(y.DEVICE); m.load_state_dict(torch.load(y.default_weights(), map_location=y.DEVICE)); m.eval()
SOLDER = y.CLASSES.index("solder_defect")

alldet = {}
for f in sorted(glob.glob("RF_Test/*.jpeg")):
    name = os.path.splitext(os.path.basename(f))[0]
    im = Image.open(f).convert("RGB"); W, H = im.size
    x = torch.from_numpy(np.array(im.resize((IMGSZ, IMGSZ)))).permute(2,0,1).float().div(255).unsqueeze(0).to(y.DEVICE)
    with torch.no_grad(): dets = y.infer(m, x, conf=0.05, iou=0.45)[0]
    sx, sy = W/IMGSZ, H/IMGSZ
    # keep only solder_defect class for this eval (labels are solder only)
    alldet[name] = [(sc,[x1*sx,y1*sy,x2*sx,y2*sy]) for (ci,sc,x1,y1,x2,y2) in dets if ci==SOLDER]

def evalset(names, conf):
    TP=FP=FN=0
    for name in names:
        im=Image.open(f"RF_Test/{name}.jpeg"); W,H=im.size
        gts=[[x1*W,y1*H,x2*W,y2*H] for (x1,y1,x2,y2) in labels[name]]
        preds=[b for (sc,b) in alldet[name] if sc>=conf]; matched=[False]*len(gts)
        for pb in preds:
            cx,cy=(pb[0]+pb[2])/2,(pb[1]+pb[3])/2; hit=-1
            for j,g in enumerate(gts):
                if not matched[j] and g[0]<=cx<=g[2] and g[1]<=cy<=g[3]: hit=j;break
            if hit>=0: matched[hit]=True; TP+=1
            else: FP+=1
        FN+=matched.count(False)
    P=TP/(TP+FP) if TP+FP else 0; R=TP/(TP+FN) if TP+FN else 0; F1=2*P*R/(P+R) if P+R else 0
    return P,R,F1,TP,FP,FN

allnames=[f"RF{i}" for i in range(1,16)]
for title,names in [("HELD-OUT boards (RF4,7,8,11 — true test)", sorted(HOLDOUT)),
                    ("ALL 15 boards (11 were in training - optimistic)", allnames)]:
    print(f"\n=== {title} ===")
    print(f"{'conf':>6}{'P':>8}{'R':>8}{'F1':>8}{'TP':>5}{'FP':>5}{'FN':>5}")
    best=None
    for c in [0.10,0.15,0.20,0.25,0.30,0.40]:
        P,R,F1,TP,FP,FN=evalset(names,c); print(f"{c:>6.2f}{P:>8.3f}{R:>8.3f}{F1:>8.3f}{TP:>5}{FP:>5}{FN:>5}")
        if best is None or F1>best[1]: best=(c,F1)
    print(f"best F1 @ conf={best[0]:.2f}")
