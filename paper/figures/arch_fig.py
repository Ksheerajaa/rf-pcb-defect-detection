"""Redraw the RF-specific detector architecture figure (Fig. 6) as a high-resolution image.
Layout follows the original figure; input/feature sizes are given for the 384-px input used in the paper.
usage: python paper/figures/arch_fig.py <input_thumb.png> <output_thumb.png> <out.png>
The two thumbnails are small example images shown at the input and output ends of the diagram."""
import argparse
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from PIL import Image
import numpy as np

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("input_thumb"); ap.add_argument("output_thumb"); ap.add_argument("out")
args = ap.parse_args()

import glob
from matplotlib import font_manager as fm
# optional: Times/Helvetica clones (Debian/Ubuntu package fonts-urw-base35); falls back to DejaVu otherwise
for f in glob.glob("/usr/share/fonts/opentype/urw-base35/Nimbus*.otf"): fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Nimbus Roman", "Times New Roman", "DejaVu Serif"]
W, H = 1150, 488
fig = plt.figure(figsize=(W / 84, H / 84))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")

C = dict(blue=("#DCE8F8", "#8FB0DA"), green=("#DDEFD9", "#93C48B"), yellow=("#FCEFC7", "#E2C26A"),
         red=("#F6D3D3", "#D98A8A"), lav=("#E7E0F1", "#A08BC2"), white=("#FFFFFF", "#6F7F99"))
FS = 7.2

def box(x0, y0, x1, y1, col, text="", fs=FS, bold=True, r=4, ls="-", lw=0.9):
    fc, ec = C[col]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.5)

def panel(x0, y0, x1, y1, title=None, ty=None, dashed=False):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=8",
                                fc="none", ec="#AFC3DD" if not dashed else "#9A9A9A", lw=0.9, ls="--" if dashed else "-"))
    if title: ax.text((x0 + x1) / 2, ty or y0 + 16, title, ha="center", va="center", fontsize=10.5, fontweight="bold", linespacing=1.3)

def arrow(pts, head=True):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color="#222222", lw=0.9, solid_capstyle="butt")
    if head:
        ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color="#222222", lw=0.9,
                    mutation_scale=7, shrinkA=0, shrinkB=0))

def cube(x, y, w, h, d=10):
    front = "#7FA6E3"; top = "#A9C4EE"; side = "#5F86C6"
    ax.add_patch(Rectangle((x, y + d), w, h, fc=front, ec="#4F6FA8", lw=0.6))
    ax.add_patch(Polygon([(x, y + d), (x + d, y), (x + w + d, y), (x + w, y + d)], fc=top, ec="#4F6FA8", lw=0.6))
    ax.add_patch(Polygon([(x + w, y + d), (x + w + d, y), (x + w + d, y + h), (x + w, y + h + d)], fc=side, ec="#4F6FA8", lw=0.6))

def thumb(path, x0, y0, x1, y1):
    im = np.asarray(Image.open(path).convert("RGB"))
    ax.imshow(im, extent=(x0, x1, y1, y0), interpolation="lanczos", zorder=3)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec="#666666", lw=0.6, zorder=4))

# ---------------- input + backbone stages
ax.text(42, 16, "Input Image", ha="center", fontsize=10, fontweight="bold")
ax.text(42, 31, "3 × 384 × 384", ha="center", fontsize=8, fontweight="bold")
thumb(args.input_thumb, 6, 40, 78, 112)
stages = [("Stem\n(Conv)", 146), ("Stage 1\n(Conv + BN + SiLU)", 196), ("Stage 2\n(Conv Block × 2)", 246),
          ("Stage 3\n(Conv Block × 2)", 296), ("Stage 4\n(Conv Block × 2)", 346)]
arrow([(42, 112), (42, 146)])
for k, (t, y) in enumerate(stages):
    box(0, y, 86, y + 34, "lav", t, fs=6.2)
    if k: arrow([(42, stages[k - 1][1] + 34), (42, y)])

# ---------------- backbone panel with feature maps
panel(112, 6, 246, 400, "Backbone\n(ResNet18)", ty=30)
P = [("P2", "48 × 48 × 128", 140, 40, 34), ("P3", "24 × 24 × 256", 196, 40, 34),
     ("P4", "12 × 12 × 512", 252, 40, 34), ("P5", "6 × 6 × 512", 316, 48, 52)]
pc = []
for k, (n, s, y, w, h) in enumerate(P):
    cube(186, y, w, h); cy = y + 10 + h / 2; pc.append((186 + w + 10, cy))
    ax.text(150, cy - 6, n, ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax.text(150, cy + 8, s, ha="center", va="center", fontsize=6.3, fontweight="bold")
    arrow([(86, stages[k + 1][1] + 17), (100, stages[k + 1][1] + 17), (100, cy), (122, cy)])

# ---------------- neck panel
panel(252, 6, 630, 400, "Neck (PAN-FPN)")
r1, r2, r3 = 88, 200, 316
UPX, CAX, CVX, RX = (280, 322), (352, 404), (436, 498), (530, 588)
box(UPX[0], r1 - 15, UPX[1], r1 + 15, "green", "Up")
box(CAX[0], r1 - 15, CAX[1], r1 + 15, "yellow", "Concat")
box(CVX[0], r1 - 15, CVX[1], r1 + 15, "blue", "Conv 3×3")
box(UPX[0], r2 - 15, UPX[1], r2 + 15, "green", "Up")
box(CAX[0], r2 - 15, CAX[1], r2 + 15, "yellow", "Concat")
box(CVX[0], r2 - 15, CVX[1], r2 + 15, "blue", "Conv 3×3")
box(272, r3 - 15, 332, r3 + 15, "blue", "Conv 3×3")
box(CAX[0], r3 - 15, CAX[1], r3 + 15, "yellow", "Concat")
box(CVX[0], r3 - 15, CVX[1], r3 + 15, "blue", "Conv 3×3")
R1, C2, R2, C3, R3 = 136, r2, 252, r3, 368
box(RX[0], R1 - 16, RX[1], R1 + 16, "red", "Conv 3×3\ns = 2", fs=6.5)
box(RX[0], C2 - 15, RX[1], C2 + 15, "yellow", "Concat")
box(RX[0], R2 - 16, RX[1], R2 + 16, "red", "Conv 3×3\ns = 2", fs=6.5)
box(RX[0], C3 - 15, RX[1], C3 + 15, "yellow", "Concat")
box(RX[0], R3 - 16, RX[1], R3 + 16, "red", "Conv 3×3\ns = 2", fs=6.5)
mx = (RX[0] + RX[1]) / 2
# backbone -> neck
arrow([pc[0], (262, pc[0][1]), (262, r1), (UPX[0], r1)])
arrow([pc[1], (262, pc[1][1]), (262, r2), (UPX[0], r2)])
arrow([pc[2], (256, pc[2][1]), (256, r3), (272, r3)])
arrow([pc[3], (256, pc[3][1] + 20), (378, pc[3][1] + 20), (378, r3 + 15)])
# rows
for r in (r1, r2):
    arrow([(UPX[1], r), (CAX[0], r)]); arrow([(CAX[1], r), (CVX[0], r)])
arrow([(332, r3), (CAX[0], r3)]); arrow([(CAX[1], r3), (CVX[0], r3)])
arrow([(301, r2 - 15), (301, 145), (378, 145), (378, r1 + 15)])
arrow([(302, r3 - 15), (302, 258), (378, 258), (378, r2 + 15)])
arrow([(CVX[1], r1), (mx, r1), (mx, R1 - 16)])
arrow([(CVX[1], r2), (RX[0], r2)])
arrow([(CVX[1], r3), (RX[0], r3)])
arrow([(mx, R1 + 16), (mx, C2 - 15)]); arrow([(mx, C2 + 15), (mx, R2 - 16)])
arrow([(mx, R2 + 16), (mx, C3 - 15)]); arrow([(mx, C3 + 15), (mx, R3 - 16)])

# ---------------- fused maps
N = [("N3", "48 × 48 × 256", R1, 8), ("N4", "24 × 24 × 256", R2, 12), ("N5", "12 × 12 × 256", R3, 22)]
nx = []
for n, s, y, h in N:
    cube(642, y - h / 2 - 5, 56, h, d=8)
    ax.text(672, y - h / 2 - 32, n, ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax.text(672, y - h / 2 - 18, s, ha="center", va="center", fontsize=6.3, fontweight="bold")
    arrow([(RX[1], y), (640, y)]); nx.append(y)

# ---------------- head
panel(722, 6, 958, 400, "Head (Decoupled, Anchor-Free)")
G = [(66, 166), (180, 280), (296, 394)]
outs = []
for (g0, g1), ny in zip(G, nx):
    panel(736, g0, 948, g1, dashed=True)
    cy, ry = g0 + 25, g1 - 25
    box(752, cy - 17, 828, cy + 17, "green", "Classification\n(Conv × 2)", fs=6.2)
    box(752, ry - 17, 828, ry + 17, "yellow", "Regression (DFL)\n(Conv × 2)", fs=6.2)
    oy = (g0 + g1) / 2
    box(864, oy - 18, 936, oy + 18, "lav", "Output\n(Per Location)", fs=6.2)
    arrow([(706, ny), (722, ny), (722, oy), (740, oy)], head=False)
    arrow([(740, oy), (740, cy), (752, cy)]); arrow([(740, oy), (740, ry), (752, ry)])
    arrow([(828, cy), (846, cy), (846, oy), (864, oy)], head=False)
    arrow([(846, oy), (846, ry), (828, ry)]); arrow([(846, cy), (828, cy)])
    arrow([(846, oy), (864, oy)])
    outs.append(oy)
box(968, 106, 1032, 360, "white", "Post-processing\n\n(DFL Decode\n\n+\n\nNMS)", fs=6.6, r=2)
for oy in outs: arrow([(936, oy), (968, oy)])
ax.text(1092, 186, "Detections", ha="center", fontsize=10, fontweight="bold")
ax.text(1092, 210, "(Bounding Boxes\n+ Scores)", ha="center", va="center", fontsize=7.5, fontweight="bold", linespacing=1.3)
thumb(args.output_thumb, 1052, 232, 1134, 314)
arrow([(1032, 273), (1052, 273)])

# ---------------- legend
panel(150, 410, 700, 482)
box(166, 424, 274, 470, "blue", "Conv 3×3\nConv + BN + SiLU", fs=6.4)
box(296, 424, 404, 470, "green", "Up\nNearest Neighbor\nUpsample ×2", fs=6.4)
box(426, 424, 534, 470, "yellow", "Concat\nChannel\nConcatenation", fs=6.4)
box(556, 428, 610, 466, "red", "Conv 3×3\ns = 2", fs=6.4)
ax.text(618, 447, "Stride-2 Conv", va="center", fontsize=6.6, fontweight="bold")
panel(722, 410, 958, 482)
for k, (a, b) in enumerate([("P2–P5", "Backbone feature maps"), ("N3–N5", "Fused feature maps"),
                            ("DFL", "Distribution Focal Loss"), ("NMS", "Non-Maximum Suppression")]):
    ax.text(734, 424 + 15 * k, a, va="center", fontsize=7, family="Nimbus Sans")
    ax.text(778, 424 + 15 * k, ": " + b, va="center", fontsize=7, family="Nimbus Sans")
fig.savefig(args.out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
