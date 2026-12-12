"""
Run the MIIC anomaly model on real RF-PCB test photos (cross-domain transfer).

Pipeline per image:
  1. Convert the RF photo to a MIIC-style input: grayscale, auto-crop the board off
     the background, and contrast-normalize so it resembles the IC microscopy the
     model was fitted on.
  2. Score patches against the MIIC normal-feature memory bank (PatchCore-style).
  3. Threshold the anomaly heatmap, extract connected-component bounding boxes,
     and draw them on the original photo with a confidence score.

NOTE: training (MIIC IC microscopy) and test (RF board macro photos) are different
domains, so detections are EXPLORATORY, not validated. See the printed caveat.

Usage examples:
  python miic_infer.py --input RF_Test
  python miic_infer.py --input RF_Test --img-size 384 --pctl 98 --crop
  python miic_infer.py --input some/other/folder --no-crop --pctl 97
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, glob, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage

import patchcore_miic as pc

DEVICE = pc.DEVICE


# --------------------------- MIIC-style conversion --------------------------
def otsu_threshold(gray):
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 255))
    total = gray.size
    sumT = np.dot(np.arange(256), hist)
    wB = sB = 0.0; varMax = 0.0; thr = 127
    for t in range(256):
        wB += hist[t]
        if wB == 0: continue
        wF = total - wB
        if wF == 0: break
        sB += t * hist[t]
        mB = sB / wB; mF = (sumT - sB) / wF
        v = wB * wF * (mB - mF) ** 2
        if v > varMax: varMax, thr = v, t
    return thr


def board_crop_box(gray, do_crop):
    """Largest bright connected component -> (x0,y0,x1,y1). Falls back to full frame."""
    H, W = gray.shape
    if not do_crop:
        return 0, 0, W, H
    g = ndimage.gaussian_filter(gray, 3)
    t = otsu_threshold(g)
    mask = g > t
    mask = ndimage.binary_closing(mask, iterations=4)
    lab, n = ndimage.label(mask)
    if n == 0:
        return 0, 0, W, H
    sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
    big = int(np.argmax(sizes)) + 1
    ys, xs = np.where(lab == big)
    area_frac = len(xs) / (H * W)
    if area_frac < 0.05 or area_frac > 0.98:      # crop looks unreliable -> full frame
        return 0, 0, W, H
    pad = 4
    return (max(0, xs.min() - pad), max(0, ys.min() - pad),
            min(W, xs.max() + pad), min(H, ys.max() + pad))


def to_miic_style(path, do_crop):
    """Return (miic_pil_gray, crop_box) ready for the model's transform."""
    orig = Image.open(path).convert("RGB")
    gray = np.array(orig.convert("L"))
    x0, y0, x1, y1 = board_crop_box(gray, do_crop)
    crop = orig.crop((x0, y0, x1, y1)).convert("L")
    crop = ImageOps.autocontrast(crop, cutoff=1)    # contrast-match toward MIIC tone
    return orig, crop, (x0, y0, x1, y1)


# ------------------------------ memory bank ---------------------------------
@torch.no_grad()
def build_or_load_bank(model, n_train, bank_size):
    cache = f"outputs/infer_bank_{pc.IMG_SIZE}_{n_train}_{bank_size}.npy"
    if os.path.exists(cache):
        mem = np.load(cache)
        print(f"Loaded cached memory bank: {mem.shape[0]:,} x {mem.shape[1]}")
        return torch.from_numpy(mem).float().to(DEVICE), mem.shape[1]
    normals = pc.list_train_normals(); random.shuffle(normals)
    paths = normals[:n_train]
    print(f"Building memory bank from {len(paths)} MIIC normal images @ {pc.IMG_SIZE}px...")
    emb, _ = pc.embed_all(model, paths, "bank")
    C = emb.shape[-1]
    feats = emb.reshape(-1, C)
    # fast random-subsample coreset (sufficient for inference visualization)
    idx = torch.randperm(feats.shape[0])[:bank_size]
    memory = feats[idx].float().to(DEVICE).contiguous()
    np.save(cache, memory.cpu().numpy())
    print(f"Memory bank: {memory.shape[0]:,} x {C}  (cached -> {cache})")
    return memory, C


@torch.no_grad()
def anomaly_map(model, memory, C, miic_gray):
    x = pc._tf(miic_gray.convert("RGB")).unsqueeze(0).to(DEVICE)
    emb, (H, W) = model(x)
    q = emb.reshape(-1, C)
    dmin = torch.empty(q.shape[0], device=DEVICE)
    for s in range(0, q.shape[0], pc.CHUNK):
        dmin[s:s+pc.CHUNK] = torch.cdist(q[s:s+pc.CHUNK], memory).min(dim=1).values
    a = dmin.reshape(1, 1, H, W)
    cw, ch = miic_gray.size
    a = F.interpolate(a, size=(ch, cw), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return ndimage.gaussian_filter(a, max(cw, ch) / 128)


def boxes_from_map(amap, pctl, min_area, max_boxes):
    T = np.percentile(amap, pctl)
    lab, n = ndimage.label(amap > T)
    found = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(xs) < min_area:
            continue
        found.append((xs.min(), ys.min(), xs.max(), ys.max(), float(amap[ys, xs].max())))
    found.sort(key=lambda b: -b[4])
    return found[:max_boxes]


def draw(orig, boxes, crop_off):
    img = orig.copy(); d = ImageDraw.Draw(img)
    ox, oy = crop_off
    try: font = ImageFont.truetype("arial.ttf", 22)
    except Exception: font = ImageFont.load_default()
    smax = max([b[4] for b in boxes], default=1.0)
    for (x0, y0, x1, y1, sc) in boxes:
        bx0, by0, bx1, by1 = x0+ox, y0+oy, x1+ox, y1+oy
        d.rectangle([bx0, by0, bx1, by1], outline=(255, 0, 0), width=4)
        conf = sc / smax
        label = f"defect {conf:.2f}"
        d.rectangle([bx0, by0-26, bx0+len(label)*12, by0], fill=(255, 0, 0))
        d.text((bx0+3, by0-25), label, fill=(255, 255, 255), font=font)
    return img


def heat_overlay(orig, amap, crop_off, crop_size):
    import matplotlib.cm as cm
    a = (amap - amap.min()) / (np.ptp(amap) + 1e-9)
    rgba = (cm.jet(a)[:, :, :3] * 255).astype(np.uint8)
    heat = Image.fromarray(rgba).resize(crop_size)
    base = orig.convert("RGB").copy()
    base.paste(Image.blend(base.crop((crop_off[0], crop_off[1],
               crop_off[0]+crop_size[0], crop_off[1]+crop_size[1])).convert("RGB"),
               heat, 0.5), (crop_off[0], crop_off[1]))
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="RF_Test", help="folder of test images")
    ap.add_argument("--out", default=None, help="output folder")
    ap.add_argument("--img-size", type=int, default=int(os.environ.get("IMG_SIZE", 384)))
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--bank-size", type=int, default=30000)
    ap.add_argument("--pctl", type=float, default=98.0, help="heatmap percentile for box threshold")
    ap.add_argument("--min-area-frac", type=float, default=0.0008, help="min box area / image area")
    ap.add_argument("--max-boxes", type=int, default=8)
    ap.add_argument("--crop", dest="crop", action="store_true", default=True)
    ap.add_argument("--no-crop", dest="crop", action="store_false")
    args = ap.parse_args()

    pc.IMG_SIZE = args.img_size
    # rebuild the transform at the requested size
    from torchvision import transforms
    pc._tf = transforms.Compose([
        transforms.Resize((pc.IMG_SIZE, pc.IMG_SIZE)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    out = args.out or f"outputs/{os.path.basename(args.input.rstrip('/'))}_pred"
    os.makedirs(out, exist_ok=True)

    print(f"Device: {DEVICE} | input: {args.input} | crop: {args.crop} | pctl: {args.pctl}")
    print("=" * 70)
    print("CAVEAT: model fitted on MIIC IC microscopy; testing on RF macro photos is")
    print("cross-domain transfer. Boxes mark the most out-of-distribution regions and")
    print("are EXPLORATORY, not validated defect detections.")
    print("=" * 70)

    model = pc.PatchFeatureExtractor().to(DEVICE)
    memory, C = build_or_load_bank(model, args.n_train, args.bank_size)

    paths = sorted([p for p in glob.glob(os.path.join(args.input, "*"))
                    if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))])
    print(f"\nFound {len(paths)} images. Writing annotated results to {out}/\n")
    print(f"{'image':<14}{'regions':>9}{'top-score':>12}")
    print("-" * 35)
    for p in paths:
        orig, miic_gray, (x0, y0, x1, y1) = to_miic_style(p, args.crop)
        amap = anomaly_map(model, memory, C, miic_gray)
        min_area = int(args.min_area_frac * amap.size)
        boxes = boxes_from_map(amap, args.pctl, min_area, args.max_boxes)
        annotated = draw(orig, boxes, (x0, y0))
        name = os.path.splitext(os.path.basename(p))[0]
        annotated.save(os.path.join(out, f"{name}_boxes.jpg"), quality=92)
        try:
            heat_overlay(orig, amap, (x0, y0), (x1-x0, y1-y0)).save(
                os.path.join(out, f"{name}_heatmap.jpg"), quality=92)
        except Exception:
            pass
        top = max([b[4] for b in boxes], default=0.0)
        print(f"{name:<14}{len(boxes):>9}{top:>12.3f}")
    print(f"\nDone. Annotated images + heatmaps saved in: {out}/")


if __name__ == "__main__":
    main()
