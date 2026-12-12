# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import csv, os, torch
from PIL import Image
import numpy as np
import yolov8_torch as y8

imgsz = 512
y8.NC = 6
ann = os.path.join('rf_pcb_dataset_v2', 'annotations_fold0.csv')
rows = list(csv.DictReader(open(ann)))

for r in rows:
    if r['split'] != 'train':
        continue
    fp = r['filepath']
    lp = os.path.splitext(os.path.join('rf_pcb_dataset_v2', fp).replace('images/normal', 'labels').replace('images/defective', 'labels'))[0] + '.txt'
    if not os.path.exists(lp):
        continue
    boxes = []
    for ln in open(lp):
        if ln.strip():
            c, cx, cy, w, h = map(float, ln.split())
            boxes.append([c, (cx - w / 2) * imgsz, (cy - h / 2) * imgsz, (cx + w / 2) * imgsz, (cy + h / 2) * imgsz])
    if not boxes:
        continue

    im = Image.open(os.path.join('rf_pcb_dataset_v2', fp)).convert('RGB').resize((imgsz, imgsz))
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255).unsqueeze(0)
    outs = y8.YOLOv8(nc=6)(x)
    anc, strd = y8.make_anchors(outs, y8.STRIDES)

    for gbox in boxes:
        g = torch.tensor([gbox], dtype=torch.float32)
        gx1, gy1, gx2, gy2 = g[:, 1], g[:, 2], g[:, 3], g[:, 4]
        gcx = (gx1 + gx2) / 2; gcy = (gy1 + gy2) / 2
        gms = torch.maximum(gx2 - gx1, gy2 - gy1)
        axN = anc[:, 0:1]; ayN = anc[:, 1:2]
        rad = (2.5 * strd.squeeze(-1)).view(-1, 1)
        inside = (axN > gx1) & (axN < gx2) & (ayN > gy1) & (ayN < gy2)
        center = ((axN - gcx).abs() < rad) & ((ayN - gcy).abs() < rad)
        smin = torch.where(strd.squeeze(-1) == 8, 0., torch.where(strd.squeeze(-1) == 16, 48., 160.)).view(-1, 1)
        smax = torch.where(strd.squeeze(-1) == 8, 64., torch.where(strd.squeeze(-1) == 16, 192., 1e9)).view(-1, 1)
        scale = (gms.view(1, -1) >= smin) & (gms.view(1, -1) <= smax)
        cand = inside & center & scale
        if not cand.any():
            print('NO ASSIGNED GT: file=', fp, 'gt=', g[0].tolist())
            print('inside=', int(inside.sum()), 'center=', int(center.sum()), 'scale=', int(scale.sum()), 'cand=', int(cand.sum()))
            raise SystemExit(1)

print('all train boxes had at least one candidate anchor')
