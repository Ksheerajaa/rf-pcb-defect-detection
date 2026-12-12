"""Build sharper, cleanly cropped versions of the original manuscript figures from the project's source images.
usage: python paper/figures/hires.py --base-dir <project root> --out-dir figures/out --arch-fig <original fig5.png>"""
import os, argparse, numpy as np
from PIL import Image, ImageFilter
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--base-dir", default=".", help="project root containing outputs/ and runs_rf/")
ap.add_argument("--out-dir", default="figures/out")
ap.add_argument("--arch-fig", default=None, help="original low-res architecture figure to upscale (optional)")
args = ap.parse_args()
B, O = args.base_dir, args.out_dir; os.makedirs(O, exist_ok=True)

def trim(im, tol=12, pad=6):
    """crop away a uniform border (white, grey or black) and leave a small white margin"""
    a = np.asarray(im.convert("RGB")).astype(int)
    bg = a[0, 0]
    diff = np.abs(a - bg).sum(2) > tol
    ys, xs = np.where(diff)
    im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    out = Image.new("RGB", (im.width + 2 * pad, im.height + 2 * pad), "white"); out.paste(im, (pad, pad)); return out

def drop_top_title(im, min_gap=10):
    """remove a matplotlib suptitle: the first band of content above the first white gap"""
    a = np.asarray(im.convert("L")).astype(int)
    rows = (a < 235).sum(1) > 2
    y = 0
    while y < len(rows) and not rows[y]: y += 1          # top white
    while y < len(rows) and rows[y]: y += 1              # title band
    g = y
    while y < len(rows) and not rows[y]: y += 1          # gap
    return im.crop((0, y, im.width, im.height)) if y - g >= min_gap else im

def shrink_gap(im, maxgap=14):
    """collapse long white horizontal bands (e.g. between a suptitle and the subplot titles)"""
    a = np.asarray(im.convert("L")).astype(int); rows = (a < 235).sum(1) > 2
    keep, run = [], 0
    for y, r in enumerate(rows):
        run = 0 if r else run + 1
        if run <= maxgap: keep.append(y)
    return Image.fromarray(np.asarray(im.convert("RGB"))[keep])

def save(im, name): im.convert("RGB").save(f"{O}/{name}", optimize=True); print(name, im.size)

# Fig. 2  Stage-1 YOLOv8 predictions (was fig6.png 663x533)
save(trim(Image.open(f"{B}/outputs/extracted_paper_images/4c4e17f8d4452ced7182a0924ac1ddeb3dd027c3.jpg"), tol=30, pad=0), "fig6.png")
# Fig. 3  MIIC normal / abnormal samples (was fig2.png 755x306)
save(trim(Image.open(f"{B}/outputs/dataset_samples.png")), "fig2.png")
# Fig. 4  PatchCore on RF2 and RF6 (was fig3.png 785x475 with faded artefacts and a cut-off title)
p = [trim(shrink_gap(Image.open(f"{B}/outputs/RF_Test_panels/{r}_panel.png").convert("RGB"))) for r in ("RF2", "RF6")]
w = max(i.width for i in p); st = Image.new("RGB", (w, sum(i.height for i in p) + 30), "white")
st.paste(p[0], ((w - p[0].width) // 2, 0)); st.paste(p[1], ((w - p[1].width) // 2, p[0].height + 30)); save(st, "fig3.png")
# Fig. 6  architecture: no larger source exists, so upscale 2x with Lanczos and a light unsharp mask (was fig5.png 1126x487)
if args.arch_fig:
    a = Image.open(args.arch_fig).convert("RGB")  # the original manuscript media/fig5.png
    save(a.resize((a.width * 2, a.height * 2), Image.LANCZOS).filter(ImageFilter.UnsharpMask(1.2, 80, 2)), "fig5.png")
# Fig. 7  synthetic validation predictions (was fig7.png 1091x493)
save(trim(drop_top_title(Image.open(f"{B}/runs_rf/val_predictions.png").convert("RGB"))), "fig7.png")
# Fig. 9  all 15 real boards, unified model (was fig1.png 1127x527)
save(trim(drop_top_title(Image.open(f"{B}/outputs/rf_test_solder/unified_final.png").convert("RGB"))), "fig1.png")
# Fig. 10 multi-scale TTA on real boards (was fig8.png 941x472)
save(trim(drop_top_title(Image.open(f"{B}/outputs/rf_test_solder/tta_nms_real.png").convert("RGB"))), "fig8.png")
