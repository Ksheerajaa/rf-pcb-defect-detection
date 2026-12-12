"""Augment the 15 real labeled RF boards -> real solder_defect training images,
merge into the dataset, and hold out a few boards as a real test set."""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import json, os, csv, random, math
from PIL import Image, ImageEnhance, ImageOps
DS = "rf_pcb_dataset"; IMG = 512; AUG_PER = 12
HOLDOUT = {"RF4", "RF7", "RF8", "RF11"}     # real test: 3 defective + 1 negative
random.seed(0)
labels = json.load(open("outputs/rf_real_labels.json"))

def load(name):
    im = Image.open(f"RF_Test/{name}.jpeg").convert("RGB").resize((IMG, IMG))
    return im, [list(b) for b in labels.get(name, [])]

def hflip(im, bx): return ImageOps.mirror(im), [[1-x2, y1, 1-x1, y2] for (x1, y1, x2, y2) in bx]
def vflip(im, bx): return ImageOps.flip(im), [[x1, 1-y2, x2, 1-y1] for (x1, y1, x2, y2) in bx]
def rot(im, bx, ang):
    im2 = im.rotate(ang, resample=Image.BILINEAR, expand=False, fillcolor=(120, 120, 120))
    a = math.radians(-ang); ca, sa = math.cos(a), math.sin(a); nb = []
    for (x1, y1, x2, y2) in bx:
        pts = []
        for (x, y) in [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]:
            dx, dy = x-0.5, y-0.5; pts.append((0.5+dx*ca-dy*sa, 0.5+dx*sa+dy*ca))
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        nb.append([max(0, min(xs)), max(0, min(ys)), min(1, max(xs)), min(1, max(ys))])
    return im2, nb

rows = []; ntr = nte = 0
for name in [f"RF{i}" for i in range(1, 16)]:
    im0, bx0 = load(name)
    is_test = name in HOLDOUT
    naug = 1 if is_test else AUG_PER
    for k in range(naug):
        im, bx = im0, [list(b) for b in bx0]
        if k > 0:
            if random.random() < 0.5: im, bx = hflip(im, bx)
            if random.random() < 0.3: im, bx = vflip(im, bx)
            if random.random() < 0.6: im, bx = rot(im, bx, random.uniform(-12, 12))
            if random.random() < 0.6: im = ImageEnhance.Brightness(im).enhance(random.uniform(0.8, 1.2))
            if random.random() < 0.5: im = ImageEnhance.Contrast(im).enhance(random.uniform(0.85, 1.2))
        bx = [b for b in bx if b[2]-b[0] > 0.01 and b[3]-b[1] > 0.01]
        sub = "defective" if bx else "normal"
        fn = f"real_{name}_a{k}.jpg"
        im.save(f"{DS}/images/{sub}/{fn}", quality=92)
        with open(f"{DS}/labels/real_{name}_a{k}.txt", "w") as f:
            for (x1, y1, x2, y2) in bx:
                f.write(f"6 {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}\n")
        dts = ";".join(f"solder_defect:{int(x1*IMG)},{int(y1*IMG)},{int(x2*IMG)},{int(y2*IMG)}" for (x1, y1, x2, y2) in bx)
        split = "realtest" if is_test else "train"
        rows.append([f"images/{sub}/{fn}", sub, dts, split])
        if is_test: nte += 1
        else: ntr += 1

# append to annotations.csv
with open(f"{DS}/annotations.csv", "a", newline="") as f:
    w = csv.writer(f)
    for r in rows: w.writerow(r)
print(f"added {ntr} real train imgs (augmented) + {nte} real-test imgs (holdout {sorted(HOLDOUT)})")
