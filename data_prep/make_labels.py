# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import json, os
from PIL import Image, ImageDraw, ImageFont
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

# my visual labels: normalized (x1,y1,x2,y2) solder-defect boxes
LABELS = {
 # user-verified negatives (no defects): RF1, RF3, RF10, RF11, RF12, RF13, RF14
 "RF1": [], "RF3": [], "RF10": [], "RF11": [], "RF12": [], "RF13": [], "RF14": [],
 "RF2": [(0.13,0.18,0.26,0.34),(0.46,0.17,0.59,0.31),(0.13,0.54,0.27,0.71),(0.46,0.55,0.61,0.71)],
 "RF4": [(0.19,0.24,0.40,0.78),(0.40,0.30,0.55,0.72),(0.36,0.13,0.50,0.24),(0.58,0.55,0.76,0.73)],
 "RF5": [(0.44,0.44,0.62,0.66),(0.46,0.25,0.57,0.36),(0.45,0.62,0.58,0.78)],
 "RF6": [(0.51,0.23,0.73,0.78),(0.37,0.42,0.52,0.66),(0.22,0.60,0.42,0.72)],
 "RF7": [(0.40,0.28,0.58,0.50),(0.44,0.55,0.62,0.75),(0.28,0.40,0.40,0.50),(0.62,0.18,0.72,0.30)],
 "RF8": [(0.46,0.40,0.58,0.72),(0.62,0.36,0.72,0.46),(0.47,0.18,0.57,0.34)],
 "RF9": [(0.20,0.24,0.40,0.46),(0.22,0.56,0.46,0.74),(0.42,0.30,0.54,0.45)],
 "RF15": [(0.46,0.85,0.58,0.97),(0.52,0.12,0.60,0.20)],
}
os.makedirs("outputs/rf_labels", exist_ok=True)
json.dump(LABELS, open("outputs/rf_real_labels.json","w"), indent=1)
try: font=ImageFont.truetype("arial.ttf",22)
except: font=ImageFont.load_default()
fs=[f"RF{i}" for i in range(1,16)]
fig,ax=plt.subplots(3,5,figsize=(22,12)); ax=ax.ravel()
tot=0
for k,name in enumerate(fs):
    im=Image.open(f"RF_Test/{name}.jpeg").convert("RGB"); W,H=im.size; d=ImageDraw.Draw(im)
    for (x1,y1,x2,y2) in LABELS.get(name,[]):
        d.rectangle([x1*W,y1*H,x2*W,y2*H],outline=(0,220,0),width=4); tot+=1
    # also save a per-image YOLO label file (class 0)
    with open(f"outputs/rf_labels/{name}.txt","w") as lf:
        for (x1,y1,x2,y2) in LABELS.get(name,[]):
            lf.write(f"0 {(x1+x2)/2:.5f} {(y1+y2)/2:.5f} {x2-x1:.5f} {y2-y1:.5f}\n")
    ax[k].imshow(im); ax[k].axis("off"); ax[k].set_title(f"{name} ({len(LABELS.get(name,[]))})",fontsize=10)
fig.suptitle(f"My solder-defect labels (green) on the 15 RF boards — {tot} boxes — VERIFY/CORRECT",fontsize=13)
plt.tight_layout(); plt.savefig("outputs/rf_labels/ALL_labels.png",dpi=80,bbox_inches="tight")
print(f"wrote {tot} labels across {len(fs)} images -> outputs/rf_real_labels.json, outputs/rf_labels/")
