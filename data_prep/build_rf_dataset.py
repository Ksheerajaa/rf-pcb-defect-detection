"""
Build a synthetic RF-PCB defect dataset (normal + defective) with ground-truth
masks and YOLO labels.

Real defective RF-PCB images are essentially unavailable publicly, so defects are
SYNTHESIZED onto normal RF board images -- the same strategy the MIIC dataset used
for its abnormal set. Normal sources: the user's RF_Test photos + Creative-Commons
RF/microwave board photos from Wikimedia Commons (see _sources/provenance.csv).

The PCB is segmented from the background, the image is CROPPED to the board, and
defects are placed ONLY inside a conservative on-board placement mask (carried
through augmentation so rotation corners never receive defects).

Defect classes:
  0 open_circuit   1 missing_copper   2 scratch   3 solder_blob

Outputs (rf_pcb_dataset/): images/{normal,defective}, masks/, labels/ (YOLO),
classes.txt, annotations.csv.
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, glob, csv, random, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance, ImageOps
from scipy import ndimage

ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset")
SRC_DIRS = [os.path.join(ROOT, "RF_Test"), os.path.join(DS, "_sources", "web")]
SEED = 42
MAX_SIDE = 1024
NORMAL_AUG = int(os.environ.get("NORMAL_AUG", 5))
DEFECT_PER_SRC = int(os.environ.get("DEFECT_PER_SRC", 22))
# Unified 7-class scheme: 6 PKU PCB-defect classes (distinct colour+shape, synthetic)
# + a realistic solder_defect class (class 6) matching the hand-soldered RF boards.
CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper", "solder_defect"]
CLASS_COLOR = {
    0: (224, 184, 86), 1: (48, 42, 40), 2: (140, 210, 224),
    3: (206, 208, 214), 4: (188, 78, 44), 5: (150, 176, 104),
}
random.seed(SEED); np.random.seed(SEED)

for sub in ["images/normal", "images/defective", "masks", "labels"]:
    os.makedirs(os.path.join(DS, sub), exist_ok=True)


def standardize(im):
    im = im.convert("RGB"); w, h = im.size; s = MAX_SIDE / max(w, h)
    return im.resize((int(w * s), int(h * s))) if s < 1 else im


def otsu(x):
    h, _ = np.histogram(x, 256, (0, 255)); tot = x.size; sm = np.dot(np.arange(256), h)
    wB = sB = 0.0; vm = 0.0; thr = 127
    for t in range(256):
        wB += h[t]
        if wB == 0: continue
        wF = tot - wB
        if wF == 0: break
        sB += t * h[t]; mB = sB / wB; mF = (sm - sB) / wF; v = wB * wF * (mB - mF) ** 2
        if v > vm: vm, thr = v, t
    return thr


def segment_board(im):
    """Return (bbox, placement_mask). Background is estimated from the image border
    colour; the board is the largest region far from that colour, with wood-brown
    tones and a safety margin removed from the placement mask."""
    arr = np.array(im.convert("RGB")).astype(float); H, W = arr.shape[:2]
    b = max(5, int(0.03 * min(H, W)))
    border = np.concatenate([arr[:b].reshape(-1, 3), arr[-b:].reshape(-1, 3),
                             arr[:, :b].reshape(-1, 3), arr[:, -b:].reshape(-1, 3)])
    bg = np.median(border, 0)
    dist = np.sqrt(((arr - bg) ** 2).sum(2))
    dn = (dist / (dist.max() + 1e-9) * 255).astype(np.uint8)
    fg = dn > otsu(dn)
    fg = ndimage.binary_opening(ndimage.binary_closing(fg, iterations=5), iterations=3)
    fg = ndimage.binary_fill_holes(fg)
    lab, n = ndimage.label(fg)

    def central():
        m = np.zeros((H, W), bool); mx, my = int(0.08 * W), int(0.08 * H)
        m[my:H - my, mx:W - mx] = True
        return (mx, my, W - mx, H - my), ndimage.binary_erosion(m, iterations=10)

    if n == 0:
        return central()
    big = int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)))) + 1
    fg = lab == big
    if not (0.08 < fg.mean() < 0.985):
        return central()
    ys, xs = np.where(fg)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]; mxc = arr.max(2); mnc = arr.min(2)
    woodish = (R > G) & (G >= B) & ((R - B) > 22) & ((mxc - mnc) > 18) & ((mxc - mnc) < 140)
    place = fg & (dist > np.percentile(dist[fg], 35)) & (~woodish)
    place = ndimage.binary_erosion(place, iterations=10)
    if place.sum() < 200:
        place = ndimage.binary_erosion(fg, iterations=8)
    return bbox, place


def sample_colors(arr, pm):
    g = arr.mean(2); inb = pm & (g > 0)
    if inb.sum() < 50:
        return (200, 200, 195), (90, 80, 70)
    hi = np.percentile(g[inb], 65); lo = np.percentile(g[inb], 25)
    sub = tuple(int(c) for c in arr[inb & (g >= hi)].mean(0)) if (inb & (g >= hi)).any() else (200, 200, 195)
    cop = tuple(int(c) for c in arr[inb & (g <= lo)].mean(0)) if (inb & (g <= lo)).any() else (90, 80, 70)
    return sub, cop


def paired_aug(im, pm, fillc, identity=False):
    """Apply identical geometric transforms to image and placement mask."""
    if identity:
        return im, pm
    if random.random() < 0.5:
        im = ImageOps.mirror(im); pm = ImageOps.mirror(pm)
    if random.random() < 0.3:
        im = ImageOps.flip(im); pm = ImageOps.flip(pm)
    if random.random() < 0.5:
        a = random.uniform(-10, 10)
        im = im.rotate(a, resample=Image.BILINEAR, expand=False, fillcolor=fillc)
        pm = pm.rotate(a, resample=Image.NEAREST, expand=False, fillcolor=0)
    if random.random() < 0.6:
        im = ImageEnhance.Brightness(im).enhance(random.uniform(0.85, 1.15))
    if random.random() < 0.5:
        im = ImageEnhance.Contrast(im).enhance(random.uniform(0.9, 1.15))
    return im, pm


def rot_rect(cx, cy, L, w, ang):
    dx, dy = math.cos(ang), math.sin(ang); px, py = -dy, dx; pts = []
    for sx, sy in [(-L/2, -w/2), (L/2, -w/2), (L/2, w/2), (-L/2, w/2)]:
        pts.append((cx + sx*dx + sy*px, cy + sx*dy + sy*py))
    return pts


def jit(c, d=12):
    return tuple(int(np.clip(v + random.randint(-d, d), 0, 255)) for v in c)


def _solder_lump(draw, mdraw, cx, cy, rx, ry, ang):
    """Draw one shiny, mottled silver-grey solder lump; update mask; return bbox."""
    ca, sa = math.cos(ang), math.sin(ang); poly = []
    for k in range(16):
        a = 2 * math.pi * k / 16 + random.uniform(-0.12, 0.12); rr = random.uniform(0.6, 1.18)
        ex, ey = rx * rr * math.cos(a), ry * rr * math.sin(a)
        poly.append((cx + ex * ca - ey * sa, cy + ex * sa + ey * ca))
    base = random.randint(158, 198)
    draw.polygon(poly, fill=(base, base, min(255, base + 6))); mdraw.polygon(poly, fill=255)
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    # metallic mottling: random dark crevices + bright grains
    for _ in range(max(4, int((x1 - x0) * (y1 - y0) / 55))):
        mx = random.uniform(x0, x1); my = random.uniform(y0, y1); rr = random.uniform(1.2, 3.5)
        tone = random.randint(110, 145) if random.random() < 0.5 else random.randint(215, 248)
        draw.ellipse((mx - rr, my - rr, mx + rr, my + rr), fill=(tone, tone, tone))
    # specular highlight
    hr = random.uniform(2, 4.5); hx = cx + random.uniform(-rx / 3, rx / 3); hy = cy + random.uniform(-ry / 3, ry / 3)
    draw.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=(252, 252, 252))
    return x0, y0, x1, y1


def _solder(draw, mdraw, cx, cy):
    """Realistic solder defect: blob / bridge / splatter."""
    ang = random.uniform(0, math.pi); m = random.random()
    if m < 0.55:
        rx = random.randint(9, 20); ry = int(rx * random.uniform(0.7, 1.0))
        return _solder_lump(draw, mdraw, cx, cy, rx, ry, ang)
    elif m < 0.8:
        rx = random.randint(20, 40); ry = random.randint(4, 8)
        return _solder_lump(draw, mdraw, cx, cy, rx, ry, ang)
    xs2 = []; ys2 = []
    for _ in range(random.randint(3, 6)):
        ox = cx + random.randint(-22, 22); oy = cy + random.randint(-22, 22); r = random.randint(3, 7)
        b = _solder_lump(draw, mdraw, ox, oy, r, r, random.uniform(0, math.pi))
        xs2 += [b[0], b[2]]; ys2 += [b[1], b[3]]
    return (min(xs2), min(ys2), max(xs2), max(ys2))


def inject(draw, mdraw, cx, cy, dtype, sub, cop, W, H):
    """Render one defect of class `dtype` (0-5 = distinct PKU shapes, 6 = solder)."""
    ang = random.uniform(0, math.pi)
    if dtype == 6:
        bb = _solder(draw, mdraw, cx, cy)
    else:
        col = jit(CLASS_COLOR[dtype], 14)
        if dtype == 0:      # missing_hole: gold disc + dark rim
            r = random.randint(8, 15); bb = (cx-r, cy-r, cx+r, cy+r)
            draw.ellipse(bb, fill=col, outline=(40, 30, 20), width=2); mdraw.ellipse(bb, fill=255)
        elif dtype == 1:    # mouse_bite: dark scalloped bites
            xs = [cx]; ys = [cy]
            for i in range(random.randint(3, 6)):
                rr = random.randint(4, 7); ox = cx + i*random.randint(6, 9); oy = cy + random.randint(-2, 2)
                draw.ellipse((ox-rr, oy-rr, ox+rr, oy+rr), fill=col); mdraw.ellipse((ox-rr, oy-rr, ox+rr, oy+rr), fill=255)
                xs += [ox-rr, ox+rr]; ys += [oy-rr, oy+rr]
            bb = (min(xs), min(ys), max(xs), max(ys))
        elif dtype in (2, 3):   # open_circuit (cyan) / short (silver): thin straight bar
            L = random.randint(28, 60); w = random.randint(3, 5); pts = rot_rect(cx, cy, L, w, ang)
            draw.polygon(pts, fill=col); mdraw.polygon(pts, fill=255)
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; bb = (min(xs), min(ys), max(xs), max(ys))
        elif dtype == 4:    # spur: copper triangle
            L = random.randint(14, 26); bw = random.randint(6, 10)
            tip = (cx + L*math.cos(ang), cy + L*math.sin(ang)); px, py = -math.sin(ang), math.cos(ang)
            tri = [(cx + bw*px, cy + bw*py), (cx - bw*px, cy - bw*py), tip]
            draw.polygon(tri, fill=col); mdraw.polygon(tri, fill=255)
            xs = [p[0] for p in tri]; ys = [p[1] for p in tri]; bb = (min(xs), min(ys), max(xs), max(ys))
        else:               # spurious_copper: green irregular blob
            r = random.randint(9, 18); poly = []
            for k in range(12):
                a = 2*math.pi*k/12; rr = r*random.uniform(0.55, 1.25)
                poly.append((cx + rr*math.cos(a), cy + rr*math.sin(a)))
            draw.polygon(poly, fill=col); mdraw.polygon(poly, fill=255)
            xs = [p[0] for p in poly]; ys = [p[1] for p in poly]; bb = (min(xs), min(ys), max(xs), max(ys))
    x0, y0, x1, y1 = bb
    return dtype, (max(0, x0), max(0, y0), min(W, x1), min(H, y1))


def main():
    sources = []
    for d in SRC_DIRS:
        sources += [p for p in glob.glob(os.path.join(d, "*"))
                    if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
    sources = sorted(sources)
    print(f"{len(sources)} normal source images")

    rows = []; n_norm = n_def = 0
    for si, sp in enumerate(sources):
        try:
            full = standardize(Image.open(sp))
        except Exception as e:
            print("skip", sp, e); continue
        bbox, place = segment_board(full)
        x0, y0, x1, y1 = bbox
        base = full.crop((x0, y0, x1, y1))
        pmask = Image.fromarray((place[y0:y1, x0:x1].astype(np.uint8) * 255)).convert("L")
        parr0 = np.array(base)
        on = np.array(pmask) > 127
        fillc = tuple(int(c) for c in parr0[on].mean(0)) if on.any() else (150, 150, 150)
        tag = f"src{si:02d}"

        for v in range(NORMAL_AUG):
            im, _ = paired_aug(base, pmask, fillc, identity=(v == 0))
            fn = f"{tag}_n{v}.jpg"; im.save(os.path.join(DS, "images/normal", fn), quality=92)
            rows.append([f"images/normal/{fn}", "normal", "", "val" if random.random() < 0.2 else "train"]); n_norm += 1

        for k in range(DEFECT_PER_SRC):
            im, pm = paired_aug(base, pmask, fillc)
            W, H = im.size
            parr = np.array(im); pa = np.array(pm) > 127
            ys, xs = np.where(pa)
            if len(xs) < 50:   # placement area vanished after rotation -> central box
                pa = np.zeros((H, W), bool); mx, my = int(0.15*W), int(0.15*H); pa[my:H-my, mx:W-mx] = True
                ys, xs = np.where(pa)
            sub, cop = sample_colors(parr, pa)
            mask = Image.new("L", (W, H), 0); d = ImageDraw.Draw(im); md = ImageDraw.Draw(mask)
            # bias solder placement toward bright/metallic (pad/trace) pixels
            gcand = np.array(im.convert("L")).astype(float)[ys, xs]
            pw = np.clip(gcand - np.percentile(gcand, 40), 0, None) ** 1.5 + 1.0
            pw = pw / pw.sum()
            labels = []
            for _ in range(random.randint(1, 4)):
                i = int(np.random.choice(len(xs), p=pw)); cx, cy = int(xs[i]), int(ys[i])
                dtype = 6 if random.random() < 0.35 else random.randrange(6)   # ~35% solder
                cls, (bx0, by0, bx1, by1) = inject(d, md, cx, cy, dtype, sub, cop, W, H)
                if bx1 - bx0 >= 2 and by1 - by0 >= 2:
                    labels.append((cls, bx0, by0, bx1, by1))
            im = Image.composite(im.filter(ImageFilter.GaussianBlur(0.6)), im,
                                 mask.filter(ImageFilter.GaussianBlur(1)))
            fn = f"{tag}_d{k}.jpg"; im.save(os.path.join(DS, "images/defective", fn), quality=92)
            mask.save(os.path.join(DS, "masks", f"{tag}_d{k}.png"))
            with open(os.path.join(DS, "labels", f"{tag}_d{k}.txt"), "w") as lf:
                for cls, a0, b0, a1, b1 in labels:
                    lf.write(f"{cls} {((a0+a1)/2)/W:.6f} {((b0+b1)/2)/H:.6f} {(a1-a0)/W:.6f} {(b1-b0)/H:.6f}\n")
            dts = ";".join(f"{CLASSES[c]}:{int(a0)},{int(b0)},{int(a1)},{int(b1)}" for c, a0, b0, a1, b1 in labels)
            rows.append([f"images/defective/{fn}", "defective", dts, "val" if random.random() < 0.2 else "train"]); n_def += 1
        print(f"  [{si+1}/{len(sources)}] {os.path.basename(sp)} done")

    with open(os.path.join(DS, "annotations.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["filepath", "label", "defects", "split"]); w.writerows(rows)
    with open(os.path.join(DS, "classes.txt"), "w") as f:
        f.write("\n".join(CLASSES) + "\n")
    print(f"\nDONE. normal={n_norm}  defective={n_def}  total={n_norm+n_def}")


if __name__ == "__main__":
    main()
