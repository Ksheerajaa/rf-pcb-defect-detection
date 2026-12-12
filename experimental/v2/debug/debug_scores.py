# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import torch
from PIL import Image
import numpy as np
import yolov8_torch as y8

y8.NC = 6
model = y8.YOLOv8(nc=6).to('cuda')
model.load_state_dict(torch.load('runs_rf_v2/fold0/best.pt', map_location='cuda'))
model.eval()

fp = 'rf_pcb_dataset_v2/images/defective/src_RF1_d0.jpg'
img = Image.open(fp).convert('RGB').resize((512, 512))
x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(255).unsqueeze(0).to('cuda')

with torch.no_grad():
    outs = model(x)
    pred = torch.cat([o.view(1, 6 + 4*16, -1) for o in outs], 2).permute(0, 2, 1)
    pred_cls = pred[..., 4*16:]
    scores = pred_cls.sigmoid()

CLASSES = ['solder_defect', 'oxidation_corrosion', 'trace_crack_open', 'copper_short_bridge', 'missing_screw', 'coil_turn_defect']
print("Class score statistics:")
for c in range(6):
    max_score = scores[0, :, c].max().item()
    mean_score = scores[0, :, c].mean().item()
    n_above_01 = (scores[0, :, c] > 0.1).sum().item()
    print(f"  {CLASSES[c]:<25}: max={max_score:.4f} mean={mean_score:.4f} n_above_0.1={n_above_01}")
