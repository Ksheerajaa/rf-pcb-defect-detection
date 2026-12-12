"""
Build side-by-side panels for every RF test image:
   Original | MIIC-style input | Anomaly heatmap | Detected boxes
Saves one panel per image plus a combined contact sheet. Reuses the cached bank.
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms

import patchcore_miic as pc
import miic_infer as mi

IMG_SIZE = int(os.environ.get("IMG_SIZE", 384))
INPUT = os.environ.get("INPUT", "RF_Test")
PCTL = float(os.environ.get("PCTL", 98.0))
OUT = f"outputs/{os.path.basename(INPUT)}_panels"
os.makedirs(OUT, exist_ok=True)

pc.IMG_SIZE = IMG_SIZE
pc._tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

model = pc.PatchFeatureExtractor().to(pc.DEVICE)
memory, C = mi.build_or_load_bank(model, 1000, 30000)

paths = sorted([p for p in glob.glob(os.path.join(INPUT, "*"))
                if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))])
print(f"{len(paths)} images -> {OUT}/")

cols = ["Original", "MIIC-style input", "Anomaly heatmap", "Detected regions"]
panels = []   # store arrays for contact sheet
for p in paths:
    name = os.path.splitext(os.path.basename(p))[0]
    orig, miic_gray, (x0, y0, x1, y1) = mi.to_miic_style(p, True)
    amap = mi.anomaly_map(model, memory, C, miic_gray)
    min_area = int(0.0008 * amap.size)
    boxes = mi.boxes_from_map(amap, PCTL, min_area, 8)
    annotated = mi.draw(orig, boxes, (x0, y0))

    fig, ax = plt.subplots(1, 4, figsize=(18, 5))
    ax[0].imshow(orig)
    ax[1].imshow(miic_gray, cmap="gray")
    ax[2].imshow(amap, cmap="jet")
    ax[3].imshow(annotated)
    for a, c in zip(ax, cols):
        a.set_title(c, fontsize=12); a.axis("off")
    fig.suptitle(f"{name}  ({len(boxes)} region(s))", fontsize=14, y=1.02)
    plt.tight_layout()
    fp = os.path.join(OUT, f"{name}_panel.png")
    plt.savefig(fp, dpi=110, bbox_inches="tight"); plt.close()
    print(f"  {name}: {len(boxes)} regions -> {os.path.basename(fp)}")

# ---- combined contact sheet: all images, 4 columns ----
n = len(paths)
fig, ax = plt.subplots(n, 4, figsize=(16, 3.0 * n))
for r, p in enumerate(paths):
    name = os.path.splitext(os.path.basename(p))[0]
    orig, miic_gray, (x0, y0, x1, y1) = mi.to_miic_style(p, True)
    amap = mi.anomaly_map(model, memory, C, miic_gray)
    min_area = int(0.0008 * amap.size)
    boxes = mi.boxes_from_map(amap, PCTL, min_area, 8)
    annotated = mi.draw(orig, boxes, (x0, y0))
    row = ax[r] if n > 1 else ax
    row[0].imshow(orig); row[1].imshow(miic_gray, cmap="gray")
    row[2].imshow(amap, cmap="jet"); row[3].imshow(annotated)
    for a in row: a.axis("off")
    row[0].set_ylabel(name, rotation=0, labelpad=30, fontsize=10)
    if r == 0:
        for a, c in zip(row, cols): a.set_title(c, fontsize=12)
plt.tight_layout()
sheet = os.path.join(OUT, "ALL_rf_panels.png")
plt.savefig(sheet, dpi=90, bbox_inches="tight"); plt.close()
print(f"\nContact sheet: {sheet}")
