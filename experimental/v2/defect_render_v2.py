"""
Photorealistic RF-PCB defect renderers -- v2 taxonomy (Tier 1, 8 classes).

Generalizes the ONE technique in build_rf_dataset.py that actually worked
(`_solder_lump`: locally-sampled colour, metallic mottling, specular highlight,
blur-composite) to every class, instead of the flat CLASS_COLOR primitives used
for the other six. Every renderer here:
  1. samples colour/tone from the REAL local pixels it's about to sit on
     (never a fixed palette constant),
  2. builds shape via layered noisy geometry, not a single clean polygon,
  3. composites with a soft alpha edge (Gaussian-blurred mask), so no defect
     has a razor-sharp painted-on boundary.

SOURCE IMAGES: RF_Test/*.jpeg ONLY -- the 15 real, physically photographed
RF-PCB boards. The CC-licensed web scrape (fetch_rf_normals.py /
rf_pcb_dataset/_sources/web/) is deliberately NOT used anywhere in this v2
pipeline: those images are a different board population (different
assemblies, cameras, lighting; several turned out on inspection to be
non-photographic diagrams/schematics with rendered text), and mixing them in
was an uncontrolled domain-shift risk for a paper whose claim is about real
RF-PCB defect detection. Every pixel used here -- as background, as a defect
placement target, as an augmentation source -- traces back to one of the 15
RF_Test boards.

NOTE -- board-level leakage: with only 15 unique physical boards and no
separate web-sourced pool of "extra normals", every train/val/test split
downstream of this file MUST be assigned at the BOARD level (all
augmented/composited variants of RF7, say, land in exactly one of
train/val/test), never at the image level. Splitting augmented images
randomly would put near-duplicate views of the same physical board on both
sides of a split and silently invalidate the evaluation.

Reuses proven, untouched infra from build_rf_dataset.py: standardize(),
segment_board(), sample_colors(), jit(), rot_rect(), paired_aug().

Classes (8, Tier 1):
  0 excess_solder_blob   1 solder_bridge       2 solder_splatter
  3 insufficient_solder  4 cold_solder_joint   5 oxidation_corrosion
  6 trace_crack_open     7 copper_short_bridge

Run standalone for a visual sanity check before wiring into a full dataset build:
  python defect_render_v2.py --preview
-> writes results_v2/figures/_class_preview_v2.png
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, math, random, colorsys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

from build_rf_dataset import standardize, segment_board, sample_colors, jit, rot_rect

ROOT = _ROOT
RF_TEST_DIR = os.path.join(ROOT, "RF_Test")
SEED = 42
random.seed(SEED); np.random.seed(SEED)

# RENDER STYLES (10) vs FINAL CLASSES (6): the 5 solder-family styles below render
# visually distinct geometry (blob vs bridge vs splatter vs starved-joint vs
# frosty-cold-joint -- see their individual r_*() functions, all unchanged) but
# are now all LABELLED as a single merged "solder_defect" class, matching the
# project's v1 model (which had one combined solder_defect class and, per
# direct user feedback, performed well) instead of v2's original 5-way split.
#
# Reason: after a real 5-fold eval run, the 5 solder styles -- deliberately
# similar-looking (all some variant of a greyish blob on a pad) -- were the
# prime suspect for hurting per-class AP through label confusion (detected
# correctly, labelled as the wrong one of five near-identical-looking classes).
# Keeping 5 separate RENDER styles (for training-data visual diversity) while
# merging their LABEL is the fix: STYLES is the old 10-item dispatch/eligibility
# space used internally and by the generation scripts; CLASSES_V2 is the new
# 6-item space actually written to labels/classes.txt/the model's output head.
# inject_v2() takes a STYLE id (0-9, unchanged) and returns a remapped CLASS id.
STYLES = [
    "excess_solder_blob", "solder_bridge", "solder_splatter", "insufficient_solder",
    "cold_solder_joint", "oxidation_corrosion", "trace_crack_open", "copper_short_bridge",
    "missing_screw", "coil_turn_defect",
]
CLASSES_V2 = [
    "solder_defect", "oxidation_corrosion", "trace_crack_open", "copper_short_bridge",
    "missing_screw", "coil_turn_defect",
]
STYLE_TO_CLASS = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0,   # all 5 solder styles -> class 0 solder_defect
                  5: 1, 6: 2, 7: 3, 8: 4, 9: 5}    # everything else: 1:1, just reindexed

# trace_crack_open (open circuit -- missing copper) and copper_short_bridge (short
# circuit -- extra copper) were deliberately NOT merged despite both being small
# trace-family classes: they are electrically opposite failure modes (open vs
# short) with different visual signatures (a gap revealing background vs a added
# bridge segment), unlike the 5 solder styles which really were just cosmetic
# variations on the same underlying defect. Revisit this if per-class results
# after the solder merge still show confusion specifically between these two.

SOLDER_FAMILY_IDS = {0, 1, 2, 3, 4}   # STYLE ids -- need real hand-solder context to be physically plausible

# Visual triage of the 15 RF_Test boards -- verify/refine this yourself against
# RF_Test/, it's a starting judgement call from inspection, not ground truth.
#   "soldered" = confirmed hand-soldered RF module (SMA + brass/copper-clad
#                carrier, visible solder joints) -> eligible for ALL 8 classes
#   "mixed"    = populated board, some solder-like features, less certain
#                -> eligible for solder-family too, at lower sampling weight
#   "bare"     = unpopulated substrate / machined-metal housing / antenna
#                array with no real solder -> trace_crack_open,
#                copper_short_bridge, oxidation_corrosion ONLY. Placing
#                solder-family defects here would repeat, in a subtler form,
#                v1's exact mistake: a physically implausible defect that
#                just happens to render convincingly.
BOARD_TRIAGE = {
    "RF1": "bare", "RF2": "mixed", "RF3": "bare",
    "RF4": "soldered", "RF5": "soldered", "RF6": "soldered", "RF7": "soldered",
    "RF8": "soldered", "RF9": "soldered",
    "RF10": "bare", "RF11": "bare", "RF12": "mixed",
    "RF13": "mixed", "RF14": "mixed", "RF15": "bare",
}
SOLDER_ELIGIBLE = [f"{k}.jpeg" for k, v in BOARD_TRIAGE.items() if v in ("soldered", "mixed")]
ALL_BOARDS = [f"{k}.jpeg" for k in BOARD_TRIAGE]

# Trace-family eligibility (classes 6/7 need a REAL etched/milled copper trace,
# not just any linear-looking metallic edge). Verified by running --preview:
# RF15 (machined brass stripline housing) initially returned a plausible-shaped
# but physically wrong placement -- the heuristic detector caught a machining
# mark, not copper -- so machined-metal-only housings are excluded here even
# though they're visually "metallic". Re-verify against your own read of
# RF_Test/ if you re-triage BOARD_TRIAGE above.
TRACE_ELIGIBLE = ["RF1.jpeg", "RF4.jpeg", "RF5.jpeg", "RF6.jpeg", "RF7.jpeg", "RF8.jpeg",
                   "RF9.jpeg", "RF11.jpeg", "RF12.jpeg", "RF13.jpeg", "RF14.jpeg"]

# Board eligibility for the two classes added after Antigravity's run ended (added
# directly, not via Antigravity). Verified by direct visual inspection of
# full-resolution crops (not guessed): every board listed was confirmed to show
# real, unambiguous hand-wound coils / real slotted screw heads at usable
# resolution before being added to these lists.
#   COIL_ELIGIBLE:  RF4-RF9, all "soldered"-family amplifier/filter modules with a
#     visible hand-wound air-core inductor. RF2/RF13/RF14 (also "soldered"/"mixed"
#     in BOARD_TRIAGE) were checked and do NOT show a clear coil -- deliberately
#     excluded here even though they're solder-eligible for other classes.
#   SCREW_ELIGIBLE: RF4-RF9 (same modules, visible slotted mounting/tuning screws)
#     PLUS RF15 (machined brass split-block housing, no solder at all, but has the
#     clearest, largest slotted screws of any of the 15 boards) -- this is NOT a
#     subset of SOLDER_ELIGIBLE, unlike COIL_ELIGIBLE, since RF15's screws are on
#     bare metal with no hand-solder work anywhere on that board.
COIL_ELIGIBLE = ["RF4.jpeg", "RF5.jpeg", "RF6.jpeg", "RF7.jpeg", "RF8.jpeg", "RF9.jpeg"]
SCREW_ELIGIBLE = ["RF4.jpeg", "RF5.jpeg", "RF6.jpeg", "RF7.jpeg", "RF8.jpeg", "RF9.jpeg"]  # RF15 dropped, see SCREW_CORNER_REGIONS note above

# ------------------------------------------------------------------ #
#  Trace detection: find real linear copper/metallic structures      #
#  (used to place trace_crack_open / copper_short_bridge ON traces,  #
#  not floating on open board fill)                                  #
# ------------------------------------------------------------------ #
def board_foreground_mask(arr):
    """Broad "is this actually the board" mask, recomputed fresh on whatever
    image is passed in (unlike segment_board()'s narrow `place` mask, which is
    (a) eroded down to only ~2% "good solder placement" pixels and (b) computed
    ONCE on the un-augmented base image, before paired_aug()'s rotation).

    This matters concretely: paired_aug() rotates by up to +/-10 degrees with
    expand=False, which exposes triangular background wedges at the image
    corners. detect_screws()'s corner-position prior and detect_coils()'s
    full-frame colour search both need to know those wedges are NOT the board
    -- verified this was a real bug, not a theoretical one, by generating 12
    augmented+injected samples and checking final defect centres against this
    mask: 100% of screw placements and ~40% of coil placements landed off-board
    before this function existed and was wired into both detectors.

    Same border-colour-distance + Otsu + morphology technique segment_board()
    uses for its own preliminary foreground mask, just re-run on the actual
    (possibly rotated) image instead of reused from before rotation.
    """
    H, W = arr.shape[:2]
    b = max(5, int(0.03 * min(H, W)))
    border = np.concatenate([arr[:b].reshape(-1, 3), arr[-b:].reshape(-1, 3),
                              arr[:, :b].reshape(-1, 3), arr[:, -b:].reshape(-1, 3)])
    bg = np.median(border, 0)
    dist = np.sqrt(((arr.astype(float) - bg) ** 2).sum(2))
    dn = (dist / (dist.max() + 1e-9) * 255).astype(np.uint8)
    thr = np.median(dn) if dn.max() == dn.min() else None
    try:
        from build_rf_dataset import otsu
        thr = otsu(dn)
    except Exception:
        thr = float(np.percentile(dn, 60))
    fg = dn > thr
    fg = ndimage.binary_opening(ndimage.binary_closing(fg, iterations=5), iterations=3)
    fg = ndimage.binary_fill_holes(fg)
    lab, n = ndimage.label(fg)
    if n == 0:
        return np.ones((H, W), dtype=bool)
    big = int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)))) + 1
    return lab == big


def detect_trace_pixels(arr, place_mask, min_px=40, max_px=6000, elong_thr=2.6):
    """Heuristic trace/linear-copper detector, numpy+scipy only.

    Approach: find locally metallic (bright, low-saturation) connected
    components inside the placement mask, keep the elongated ones (thin and
    long -> likely traces/leads rather than blobs/pads), and estimate each
    component's principal orientation via 2x2 covariance-matrix eigenvectors
    (standard PCA elongation/orientation trick).

    This is a heuristic, not a general vision model -- inspect the debug
    overlay (--preview) on your own images and retune the percentile/elong_thr
    if it over- or under-selects on a given board style.

    Returns: (trace_mask: HxW bool, components: list of dict(points, angle, len))
    """
    H, W = arr.shape[:2]
    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    bright = arr.mean(2)
    sat = arr.max(2) - arr.min(2)          # low sat ~ metallic/grey, not board silkscreen colour
    thr = np.percentile(bright[place_mask], 55) if place_mask.any() else 128
    metallic = (bright > thr) & (sat < 60) & place_mask
    metallic = ndimage.binary_opening(metallic, iterations=1)
    lab, n = ndimage.label(metallic)
    trace_mask = np.zeros((H, W), bool)
    comps = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if not (min_px <= len(xs) <= max_px):
            continue
        pts = np.stack([xs, ys], 1).astype(float)
        mean = pts.mean(0); c = pts - mean
        cov = (c.T @ c) / max(1, len(pts) - 1)
        evals, evecs = np.linalg.eigh(cov)
        elong = math.sqrt(max(evals[-1], 1e-6) / max(evals[0], 1e-6))
        if elong < elong_thr:
            continue
        trace_mask[ys, xs] = True
        vx, vy = evecs[:, -1]
        comps.append({"points": pts, "angle": math.atan2(vy, vx),
                       "len": 4 * math.sqrt(evals[-1]), "mean": mean})
    return trace_mask, comps


def edge_biased_points(place_mask, dist, n=200):
    """Sample points biased toward the OUTER edge of the placement region
    (oxidation/corrosion physically starts at exposed edges, not board centre)."""
    ys, xs = np.where(place_mask)
    if len(xs) == 0:
        return np.array([]), np.array([])
    d = dist[ys, xs].astype(float)
    w = 1.0 / (d + 3.0)                      # closer to edge (small dist) -> higher weight
    w = w / w.sum()
    idx = np.random.choice(len(xs), size=min(n, len(xs)), replace=False, p=w)
    return xs[idx], ys[idx]


def detect_coils(arr, search_mask, min_px=150, max_px=None, elong_thr=4.0, sat_thr=0.32):
    """Heuristic hand-wound-coil detector, colour + shape based (unlike
    detect_trace_pixels, which is pure shape/metallic-brightness -- screw heads
    and board metal are nearly the same colour as the board, but enameled copper
    coil wire is not). Calibrated against real pixel samples taken directly from
    RF9's two visible coils: wire pixels sit around hue 0.05-0.09 (orange-brown),
    saturation > 0.35, moderate value (~0.3-0.6, darker than specular metal
    highlights). Same PCA-elongation trick as detect_trace_pixels, but INVERTED --
    coils are compact/oval, not thin and long, so elong_thr is a much looser upper
    bound (allow up to 4:1 to cover a coil viewed at a shallow angle) rather than a
    lower bound to select for.

    This is a heuristic tuned on 6 real photos, not a general vision model --
    verify by eye via --preview on your own boards before trusting it further.
    Returns a list of dicts: {points, mean (cx,cy), radius}.
    """
    H, W = arr.shape[:2]
    if max_px is None:
        max_px = int(0.04 * H * W)   # a coil shouldn't be more than ~4% of the board crop
    r, g, b = arr[..., 0] / 255.0, arr[..., 1] / 255.0, arr[..., 2] / 255.0
    maxc = np.maximum(np.maximum(r, g), b); minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    s = np.where(maxc > 0, (maxc - minc) / np.where(maxc == 0, 1, maxc), 0)
    # hue (vectorized, cheap approximation good enough for a coarse colour mask)
    delta = maxc - minc + 1e-9
    hue = np.zeros_like(maxc)
    rm = (maxc == r); gm = (maxc == g) & ~rm; bm = (~rm) & (~gm)
    hue[rm] = ((g[rm] - b[rm]) / delta[rm]) % 6
    hue[gm] = (b[gm] - r[gm]) / delta[gm] + 2
    hue[bm] = (r[bm] - g[bm]) / delta[bm] + 4
    hue = (hue / 6.0) % 1.0
    # NOTE: deliberately NOT intersected with build_rf_dataset.py's segment_board()
    # placement mask -- that mask is biased toward bright/shiny "good solder
    # placement" pixels (verified: covers ~2% of a typical board crop) and, when
    # tested, excluded every real coil's pixels entirely (coil wire is darker and
    # more saturated than the shiny metal that mask selects for). Callers should
    # pass a broad "inside the board crop" mask here, not the narrow solder-bias
    # placement mask -- see preview()/build_rf_dataset_v2.py for the working call.
    coil_color = (hue > 0.02) & (hue < 0.13) & (s > sat_thr) & (v > 0.15) & (v < 0.75) & search_mask
    coil_color = ndimage.binary_closing(coil_color, iterations=1)
    coil_color = ndimage.binary_opening(coil_color, iterations=1)
    lab, n = ndimage.label(coil_color)
    comps = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if not (min_px <= len(xs) <= max_px):
            continue
        pts = np.stack([xs, ys], 1).astype(float)
        mean = pts.mean(0); c = pts - mean
        cov = (c.T @ c) / max(1, len(pts) - 1)
        evals, evecs = np.linalg.eigh(cov)
        elong = math.sqrt(max(evals[-1], 1e-6) / max(evals[0], 1e-6))
        if elong > elong_thr:
            continue   # too thin/long to be a coil -- probably a trace or wire lead caught by the colour mask
        radius = math.sqrt(len(pts) / math.pi)
        comps.append({"points": pts, "mean": mean, "radius": radius})
    comps.sort(key=lambda c: -len(c["points"]))
    return comps


# Approximate screw locations as FRACTIONS of the board bbox (fx, fy in [0,1]),
# not exact pixel coordinates. Grounded by directly inspecting grid-overlaid
# full-resolution crops of all 7 screw-eligible boards (not guessed): RF4-9 are
# the same module family (square/rectangular brass carrier) and all show a
# mounting screw reliably near each of the 4 corners -- a plain circularity+
# brightness detector (tried first) could NOT separate real screw heads from
# round solder blobs, which share almost the same visual signature on these
# boards (both round, bright, metallic, similar size); the corner-position
# prior sidesteps that confusion entirely, since solder work on these modules
# clusters around the CENTER feedline, never the corners. RF15 (a machined
# split-block housing, different geometry, no square-module corners) gets its
# own region: two screws along the visible left flange edge, not 4 corners.
SCREW_CORNER_REGIONS = {
    "default": [(0.10, 0.09), (0.90, 0.09), (0.10, 0.93), (0.90, 0.93)],
}
# RF15 (machined split-block housing) was tried with a hand-estimated edge-region
# override and it missed badly (both estimated points landed on the background
# table, not the housing) -- rather than keep guessing coordinates with no more
# visual verification budget, RF15 is excluded from SCREW_ELIGIBLE below instead
# of shipping an unverified guess. Re-add it with a verified region if you want
# that board's screws included.


def _local_circular_candidate(arr, cx0, cy0, window, fg_mask, min_px=250, max_px=3200, elong_thr=1.8):
    """Search a small window around an expected screw position for the best
    circular metallic blob, refining a fractional-position prior with actual
    pixel evidence instead of trusting the fixed fraction blindly.

    `fg_mask` (from board_foreground_mask()) is checked before EVERY return,
    including the fallback -- a real bug, not a hypothetical one: without this
    check, 100% of screw placements landed on the background wedges exposed by
    paired_aug()'s rotation in a 12-trial test (the fixed fractional corner
    position is only correct for an un-rotated frame; after rotation the local
    window search routinely finds nothing plausible and used to fall back to
    the now-wrong raw fractional point unconditionally). Returns None (not a
    guessed point) if no on-board candidate can be found at all.
    """
    H, W = arr.shape[:2]
    x0, y0 = max(0, int(cx0 - window)), max(0, int(cy0 - window))
    x1, y1 = min(W, int(cx0 + window)), min(H, int(cy0 + window))
    if x1 <= x0 or y1 <= y0:
        return None
    sub = arr[y0:y1, x0:x1]
    bright = sub.mean(2); sat = sub.max(2) - sub.min(2)
    if bright.size == 0:
        return None
    thr = np.percentile(bright, 40)
    metallic = ndimage.binary_opening((bright > thr) & (sat < 60), iterations=1)
    lab, n = ndimage.label(metallic)
    best = None
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if not (min_px <= len(xs) <= max_px):
            continue
        pts = np.stack([xs, ys], 1).astype(float)
        mean = pts.mean(0); c = pts - mean
        cov = (c.T @ c) / max(1, len(pts) - 1)
        evals, _ = np.linalg.eigh(cov)
        elong = math.sqrt(max(evals[-1], 1e-6) / max(evals[0], 1e-6))
        if elong > elong_thr:
            continue
        radius = math.sqrt(len(pts) / math.pi)
        if radius < 9 or radius > 45:
            continue
        abs_mean = mean + [x0, y0]
        amx, amy = int(round(abs_mean[0])), int(round(abs_mean[1]))
        if not (0 <= amy < H and 0 <= amx < W) or not fg_mask[amy, amx]:
            continue   # candidate itself sits off-board -- e.g. a rotated-in background wedge edge
        d = math.hypot(mean[0] - window, mean[1] - window)
        if best is None or d < best[0]:
            best = (d, abs_mean, radius)
    if best is not None:
        return {"mean": best[1], "radius": best[2]}
    # nothing found -- try the raw fractional point ONLY if it's actually on the board;
    # otherwise give up on this corner rather than guess
    fcx, fcy = int(round(cx0)), int(round(cy0))
    if 0 <= fcy < H and 0 <= fcx < W and fg_mask[fcy, fcx]:
        return {"mean": np.array([cx0, cy0]), "radius": 16.0}
    return None


def detect_screws(arr, board_key, window_frac=0.16, fg_mask=None):
    """Corner-position-prior screw detector (see SCREW_CORNER_REGIONS docstring
    for why this replaced a pure circularity detector). `board_key` is the
    source filename (e.g. "RF9.jpeg") used to select RF15's edge-region
    override vs. the default 4-corner prior. `fg_mask` should be
    board_foreground_mask(arr) computed by the caller on THIS SAME (possibly
    augmented/rotated) array -- if omitted it's computed here, but callers
    processing many images should compute it once and pass it in. Returns a
    list of dicts: {mean (cx,cy), radius} -- entries where no on-board
    candidate was found are simply omitted, not guessed.
    """
    H, W = arr.shape[:2]
    if fg_mask is None:
        fg_mask = board_foreground_mask(arr)
    regions = SCREW_CORNER_REGIONS.get(board_key, SCREW_CORNER_REGIONS["default"])
    window = window_frac * min(H, W)
    out = []
    for fx, fy in regions:
        cx0, cy0 = fx * W, fy * H
        cand = _local_circular_candidate(arr, cx0, cy0, window, fg_mask)
        if cand is not None:
            out.append(cand)
    return out


# ------------------------------------------------------------------ #
#  Shared micro-texture helpers                                       #
# ------------------------------------------------------------------ #
def _blob_poly(cx, cy, r, ang=0.0, irregularity=0.22, k=14):
    poly = []
    for i in range(k):
        a = 2 * math.pi * i / k + random.uniform(-0.15, 0.15)
        rr = r * random.uniform(1 - irregularity, 1 + irregularity)
        poly.append((cx + rr * math.cos(a + ang), cy + rr * math.sin(a + ang)))
    return poly


def _mottle(draw, x0, y0, x1, y1, n_grain, dark_range, bright_range, bright_p=0.5):
    for _ in range(n_grain):
        mx = random.uniform(x0, x1); my = random.uniform(y0, y1); rr = random.uniform(1.0, 3.2)
        tone = random.randint(*bright_range) if random.random() < bright_p else random.randint(*dark_range)
        draw.ellipse((mx - rr, my - rr, mx + rr, my + rr), fill=(tone, tone, tone))


def _specular(draw, cx, cy, rx, ry):
    hr = random.uniform(2, 4.2)
    hx = cx + random.uniform(-rx / 3, rx / 3); hy = cy + random.uniform(-ry / 3, ry / 3)
    draw.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=(252, 252, 252))


def _soft_composite(im, patch_layer, alpha_mask, blur=1.2):
    """Alpha-blend patch_layer onto im using a blurred mask -> no hard edges."""
    am = alpha_mask.filter(ImageFilter.GaussianBlur(blur))
    return Image.composite(patch_layer, im, am)


# ------------------------------------------------------------------ #
#  Tier-1 renderers                                                    #
#  Each returns (bbox) and draws onto `layer` (RGBA-ish via draw) and  #
#  `mdraw` (mask); caller composites `layer` with soft alpha via       #
#  _soft_composite so blending is consistent across all 8 classes.     #
# ------------------------------------------------------------------ #
def r_excess_solder_blob(draw, mdraw, cx, cy, cop):
    ang = random.uniform(0, math.pi)
    rx = random.randint(9, 19); ry = int(rx * random.uniform(0.7, 1.0))
    poly = _blob_poly(cx, cy, (rx + ry) / 2, ang, 0.18, 16)
    base = random.randint(160, 198)
    draw.polygon(poly, fill=(base, base, min(255, base + 6))); mdraw.polygon(poly, fill=255)
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    _mottle(draw, x0, y0, x1, y1, max(4, int((x1 - x0) * (y1 - y0) / 55)), (110, 145), (215, 248))
    _specular(draw, cx, cy, rx, ry)
    return x0, y0, x1, y1


def r_solder_bridge(draw, mdraw, cx, cy, cop):
    """Elongated bridge connecting two nearby pad-like points -- the class
    that is electrically the most damaging for RF isolation."""
    ang = random.uniform(0, math.pi)
    L = random.randint(22, 42); w = random.randint(4, 8)
    pts = rot_rect(cx, cy, L, w, ang)
    # bulge the two ends slightly (pad blobs) so it doesn't read as a ruler-straight bar
    poly = []
    for (px, py) in pts:
        poly.append((px + random.uniform(-1.5, 1.5), py + random.uniform(-1.5, 1.5)))
    base = random.randint(155, 190)
    draw.polygon(poly, fill=(base, base, min(255, base + 8))); mdraw.polygon(poly, fill=255)
    for end in (0, 1):
        ex, ey = (cx - L / 2 * math.cos(ang), cy - L / 2 * math.sin(ang)) if end == 0 else \
                  (cx + L / 2 * math.cos(ang), cy + L / 2 * math.sin(ang))
        r2 = w * random.uniform(0.9, 1.3)
        bb = (ex - r2, ey - r2, ex + r2, ey + r2)
        draw.ellipse(bb, fill=(base + 6, base + 6, min(255, base + 12))); mdraw.ellipse(bb, fill=255)
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    _mottle(draw, min(xs), min(ys), max(xs), max(ys), 6, (120, 150), (220, 250))
    return min(xs), min(ys), max(xs), max(ys)


def r_solder_splatter(draw, mdraw, cx, cy, cop):
    xs2 = []; ys2 = []
    for _ in range(random.randint(4, 7)):
        ox = cx + random.randint(-24, 24); oy = cy + random.randint(-24, 24)
        r = random.randint(2, 6)
        poly = _blob_poly(ox, oy, r, random.uniform(0, math.pi), 0.3, 10)
        base = random.randint(150, 195)
        draw.polygon(poly, fill=(base, base, min(255, base + 5))); mdraw.polygon(poly, fill=255)
        if random.random() < 0.6:
            _specular(draw, ox, oy, r, r)
        xs2 += [p[0] for p in poly]; ys2 += [p[1] for p in poly]
    return min(xs2), min(ys2), max(xs2), max(ys2)


def r_insufficient_solder(draw, mdraw, cx, cy, cop):
    """Starved / cracked fillet: smaller, duller, with visible voids -- the
    opposite failure mode from excess solder, easy to confuse only if both
    are rendered with the same gloss, so this one is deliberately matte."""
    ang = random.uniform(0, math.pi)
    r = random.randint(6, 11)
    poly = _blob_poly(cx, cy, r, ang, 0.28, 12)
    base = random.randint(130, 158)          # duller than excess-solder's 160-198
    draw.polygon(poly, fill=(base, base - 4, base - 8)); mdraw.polygon(poly, fill=255)
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    # visible voids where wetting failed -- small dark craters, no specular highlight
    for _ in range(random.randint(2, 4)):
        vx = random.uniform(x0, x1); vy = random.uniform(y0, y1); vr = random.uniform(1.0, 2.6)
        draw.ellipse((vx - vr, vy - vr, vx + vr, vy + vr), fill=(base - 45, base - 45, base - 45))
    return x0, y0, x1, y1


def r_cold_solder_joint(draw, mdraw, cx, cy, cop):
    """Grainy / cratered / frosty -- NO specular highlight (that's the whole
    visual signature vs. a healthy shiny joint)."""
    ang = random.uniform(0, math.pi)
    r = random.randint(8, 16)
    poly = _blob_poly(cx, cy, r, ang, 0.34, 14)      # more irregular outline than a healthy joint
    base = random.randint(140, 165)
    draw.polygon(poly, fill=(base, base - 2, base - 6)); mdraw.polygon(poly, fill=255)
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    _mottle(draw, x0, y0, x1, y1, max(6, int((x1 - x0) * (y1 - y0) / 30)),
            (base - 35, base - 10), (base + 5, base + 25), bright_p=0.35)   # dense, mostly dull grains
    return x0, y0, x1, y1


def r_oxidation_corrosion(im, mask, cx, cy, local_rgb):
    """Dull/dark tarnish patch -- rendered as a partial-opacity colour/tone
    SHIFT of the real underlying pixels (HSV darken + brown/green tint +
    grain), not an opaque paint-over, so the original copper/brass texture
    still shows through -- exactly what tarnish looks like.

    Placement/strength is content-aware: patches that land mostly on
    already-bright/metallic pixels (solder, pad, specular glare) are pulled
    darker and less saturated than patches landing on duller laminate/copper,
    since real tarnish reads very differently on shiny vs. dull base metal --
    a fixed darken factor looked flat/painted-on when it happened to straddle
    a bright pad (see results_v2/figures/_class_preview_v2.png row 6 col 1)."""
    W, H = im.size
    r = random.randint(12, 26)
    poly = _blob_poly(cx, cy, r, random.uniform(0, math.pi), 0.35, 16)
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    x0, y0 = max(0, int(min(xs))), max(0, int(min(ys)))
    x1, y1 = min(W, int(max(xs)) + 1), min(H, int(max(ys)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = np.array(im.crop((x0, y0, x1, y1))).astype(float) / 255.0
    h, s, v = np.vectorize(colorsys.rgb_to_hsv)(patch[..., 0], patch[..., 1], patch[..., 2])
    bright_frac = float((v > 0.72).mean())          # how much of the patch is shiny/pad/glare
    darken = random.uniform(0.40, 0.55) if bright_frac > 0.35 else random.uniform(0.55, 0.78)
    tint = random.choice([0.08, 0.30])       # 0.08 ~ brown/copper-oxide, 0.30 ~ green tarnish
    h = tint + np.random.uniform(-0.02, 0.02, h.shape)
    s = np.clip(s * random.uniform(0.45, 0.75) + random.uniform(0.18, 0.32), 0, 1)   # floor raised: tarnish is never fully desaturated
    v = np.clip(v * darken, 0, 1)
    v = v * (1 + np.random.uniform(-0.09, 0.09, v.shape))   # grain
    r2, g2, b2 = np.vectorize(colorsys.hsv_to_rgb)(h, s, np.clip(v, 0, 1))
    tinted = (np.stack([r2, g2, b2], -1) * 255).astype(np.uint8)
    layer = im.copy(); layer.paste(Image.fromarray(tinted), (x0, y0))
    md = ImageDraw.Draw(mask); md.polygon(poly, fill=255)
    alpha = Image.new("L", im.size, 0)
    ImageDraw.Draw(alpha).polygon(poly, fill=random.randint(165, 225))   # PARTIAL opacity, texture bleeds through
    return layer, alpha, (x0, y0, x1, y1)


def r_trace_crack_open(im, mask, comp, sub_col):
    """Hairline break cut directly across a detected trace component, filled
    with the locally sampled substrate tone (not white) with a thin dark
    shadow on each cut edge for depth.

    Size increased ~1.7x from the original (gap 5-10 -> 9-16, width 10-18 ->
    18-30) after directly measuring GT box sizes across the real dataset: this
    class's median box was 8.0px at the network's 512px input resolution, with
    50.7% of instances SMALLER than a single stride-8 anchor cell -- the
    detector has no anchor position that can center on and bound something
    that small, so it wasn't a training problem, it was a "the object doesn't
    fit the detector's finest resolution" problem. Confirmed by eval_kfold.py:
    this class scored exactly 0.000 mAP@50 in all 5 folds, not just low.
    """
    mean = comp["mean"]; ang = comp["angle"]
    tlen = min(comp["len"], 40)
    cx, cy = mean[0] + random.uniform(-tlen / 4, tlen / 4), mean[1] + random.uniform(-tlen / 4, tlen / 4)
    perp = ang + math.pi / 2
    gap = random.uniform(13, 20); width = random.uniform(18, 30)   # gap floor raised again --
    # first bump (5-10 -> 9-16) still left 16.1% of instances under 8px on re-measurement,
    # since the AABB of a rotated rect is often dominated by the SMALLER (gap) dimension,
    # not width; verified this second bump against real regenerated samples before shipping.
    dx, dy = math.cos(perp), math.sin(perp); px, py = math.cos(ang), math.sin(ang)
    poly = [(cx - gap/2*dx - width/2*px + random.uniform(-1,1), cy - gap/2*dy - width/2*py + random.uniform(-1,1)),
            (cx + gap/2*dx - width/2*px + random.uniform(-1,1), cy + gap/2*dy - width/2*py + random.uniform(-1,1)),
            (cx + gap/2*dx + width/2*px + random.uniform(-1,1), cy + gap/2*dy + width/2*py + random.uniform(-1,1)),
            (cx - gap/2*dx + width/2*px + random.uniform(-1,1), cy - gap/2*dy + width/2*py + random.uniform(-1,1))]
    draw = ImageDraw.Draw(im)
    # was: fill=sub_col (exact substrate-color match) -- two size bumps already
    # landed with zero effect on this class's mAP (still 0.000 across all 5
    # folds after both), and the diagnostic's max-confidence-ever reading for
    # this class was only 0.15 (vs 0.7-0.99 for classes that DO train), well
    # below the eval threshold -- a genuine low-signal problem, not a size or
    # localization one. A real cut into a substrate reveals a shadowed
    # crevice, not a flat color-matched patch, so darkening the fill is both
    # more realistic AND gives the detector actual contrast to find.
    crack_fill = tuple(max(0, int(c * 0.5)) for c in sub_col)
    draw.polygon(poly, fill=crack_fill)
    # dark shadow lines along the two cut edges for a bit of depth
    e1 = [(cx - gap/2*dx - width/2*px, cy - gap/2*dy - width/2*py),
          (cx - gap/2*dx + width/2*px, cy - gap/2*dy + width/2*py)]
    e2 = [(cx + gap/2*dx - width/2*px, cy + gap/2*dy - width/2*py),
          (cx + gap/2*dx + width/2*px, cy + gap/2*dy + width/2*py)]
    sh = tuple(max(0, c - 70) for c in sub_col)   # deeper shadow (was -40) for a sharper visible edge
    draw.line(e1, fill=sh, width=2); draw.line(e2, fill=sh, width=2)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def r_copper_short_bridge(im, mask, p1, p2, cop_col):
    """Thin, locally-coloured copper bridge connecting two nearby trace
    points -- distinct from solder_bridge (that's solder-family gloss; this
    is bare/etch-residue copper colour, subtler, no specular highlight).

    Width increased ~2x (2.5-5 -> 6-10) after measuring real GT box sizes:
    this class's median box was 8.7px at 512px input, 44.4% below one stride-8
    anchor cell -- same root cause and same 0.000 mAP@50 (all 5 folds) as
    r_trace_crack_open. L (bridge length) is left alone since it's set by the
    actual distance between two real trace points, not an arbitrary parameter.
    """
    cx, cy = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
    L = math.hypot(p2[0] - p1[0], p2[1] - p1[1]); ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    w = random.uniform(6, 10)
    pts = rot_rect(cx, cy, L, w, ang)
    # was: jit(cop_col, 10) -- near-exact copper-color match, same zero-signal
    # problem as r_trace_crack_open (max confidence ever seen: 0.25, versus
    # 0.7-0.99 for classes that train), confirmed independent of the width fix
    # above (which landed with no mAP change). A real solder-bridge short is
    # usually duller/darker than clean etched copper -- oxidized or flux-
    # residue-coated -- so shifting the tone down is realistic AND detectable.
    col = tuple(max(0, int(c * 0.65)) for c in jit(cop_col, 10))
    draw = ImageDraw.Draw(im)
    draw.polygon(pts, fill=col)
    edge = tuple(max(0, c - 50) for c in col)
    draw.line(list(pts) + [pts[0]], fill=edge, width=1)
    for _ in range(max(2, int(L / 8))):
        t = random.uniform(0, 1)
        mx = p1[0] + t * (p2[0] - p1[0]) + random.uniform(-1, 1)
        my = p1[1] + t * (p2[1] - p1[1]) + random.uniform(-1, 1)
        tone = tuple(np.clip(np.array(col) + random.randint(-14, 14), 0, 255).astype(int))
        draw.ellipse((mx - 1, my - 1, mx + 1, my + 1), fill=tuple(int(c) for c in tone))
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def r_missing_screw(im, mask, screw):
    """Paint over a detected screw location with an empty recessed hole -- the
    most visually distinctive and physically correct rendering of "missing
    screw" (screw absent, countersunk hole exposed). Simpler and more reliable
    than attempting a rotated/stripped-screw variant, and matches how a missing
    screw actually reads in a macro photo: a dark void where a bright disc used
    to be, not a subtly-wrong disc."""
    cx, cy = screw["mean"]; r = screw["radius"] * random.uniform(0.85, 1.05)
    W, H = im.size
    x0, y0 = max(0, int(cx - r - 3)), max(0, int(cy - r - 3))
    x1, y1 = min(W, int(cx + r + 3)), min(H, int(cy + r + 3))
    if x1 <= x0 or y1 <= y0:
        return None
    draw = ImageDraw.Draw(im)
    n_rings = 6
    for i in range(n_rings, 0, -1):
        rr = r * i / n_rings
        dark = int(20 + 55 * (i / n_rings))   # darkest near centre (looking into the hole), lighter outward
        draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(dark, dark, dark))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(15, 15, 15), width=2)   # rim shadow
    for _ in range(int(r * 1.2)):   # interior grain so it doesn't read as a flat painted disc
        mx = cx + random.uniform(-r * 0.8, r * 0.8); my = cy + random.uniform(-r * 0.8, r * 0.8)
        if (mx - cx) ** 2 + (my - cy) ** 2 > r * r:
            continue
        rr = random.uniform(0.5, 1.5)
        tone = random.randint(15, 55)
        draw.ellipse((mx - rr, my - rr, mx + rr, my + rr), fill=(tone, tone, tone))
    ImageDraw.Draw(mask).ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    return x0, y0, x1, y1


def r_coil_turn_defect(im, mask, coil, cop_col):
    """Cut a short gap across one winding at the coil's outer edge -- a missing
    or broken turn. Same cut-and-shadow technique as r_trace_crack_open (sample
    local colour, cut a gap, add dark shadow edges), applied tangentially to a
    point on the coil's boundary instead of along a straight trace. Filled with
    the locally-sampled METAL colour (cop_col), not substrate/dielectric colour
    -- these coils sit directly on the module's metal ground plane/carrier, not
    exposed fibreglass, so metal is what would actually show through a gap."""
    # Size increased ~1.7x (break_len 5-9 -> 9-15, wire_span 8-14 -> 14-22) after
    # measuring real GT box sizes: this class's median box was 7.5px at 512px
    # input, 62.8% below one stride-8 anchor cell -- the WORST of the three
    # undersized classes, and it scored worst too (0.032 mAP@50 vs the other
    # two's exact 0.000 -- coil_turn_defect happened to have just enough
    # larger instances to register a nonzero but still essentially unusable
    # number). Same root cause as r_trace_crack_open/r_copper_short_bridge.
    cx, cy = coil["mean"]; r = coil["radius"]
    ang = random.uniform(0, 2 * math.pi)
    gx, gy = cx + r * 0.85 * math.cos(ang), cy + r * 0.85 * math.sin(ang)
    tang = ang + math.pi / 2
    break_len = random.uniform(9, 15)    # gap ALONG the wire's run -- the actual break
    wire_span = random.uniform(14, 22)   # extent ACROSS the wire's thickness -- fully crosses one turn
    dx, dy = math.cos(tang), math.sin(tang)
    px, py = math.cos(ang), math.sin(ang)
    poly = [
        (gx - break_len / 2 * dx - wire_span / 2 * px, gy - break_len / 2 * dy - wire_span / 2 * py),
        (gx + break_len / 2 * dx - wire_span / 2 * px, gy + break_len / 2 * dy - wire_span / 2 * py),
        (gx + break_len / 2 * dx + wire_span / 2 * px, gy + break_len / 2 * dy + wire_span / 2 * py),
        (gx - break_len / 2 * dx + wire_span / 2 * px, gy - break_len / 2 * dy + wire_span / 2 * py),
    ]
    draw = ImageDraw.Draw(im)
    fill = jit(cop_col, 8)
    draw.polygon(poly, fill=fill)
    sh = tuple(max(0, c - 35) for c in fill)
    e1 = [(gx - break_len / 2 * dx - wire_span / 2 * px, gy - break_len / 2 * dy - wire_span / 2 * py),
          (gx - break_len / 2 * dx + wire_span / 2 * px, gy - break_len / 2 * dy + wire_span / 2 * py)]
    e2 = [(gx + break_len / 2 * dx - wire_span / 2 * px, gy + break_len / 2 * dy - wire_span / 2 * py),
          (gx + break_len / 2 * dx + wire_span / 2 * px, gy + break_len / 2 * dy + wire_span / 2 * py)]
    draw.line(e1, fill=sh, width=1); draw.line(e2, fill=sh, width=1)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


# ------------------------------------------------------------------ #
#  Unified dispatcher                                                  #
# ------------------------------------------------------------------ #
SOLDER_FAMILY = {0: r_excess_solder_blob, 1: r_solder_bridge, 2: r_solder_splatter,
                  3: r_insufficient_solder, 4: r_cold_solder_joint}


def inject_v2(im, mask, cls, ctx):
    """Render one defect of class `cls` (0-9) onto `im`/`mask` in place.
    `ctx` = dict with keys: sub, cop (local colours), trace_mask, trace_comps,
    place_mask, dist (distance-from-background transform), W, H, and (for
    classes 8/9 added after Antigravity's run ended) screws, coils -- lists of
    detect_screws()/detect_coils() candidates for the current source image.
    Returns (cls, bbox) or None if this class couldn't find a valid site
    this call (caller should retry with a different point/class)."""
    W, H = ctx["W"], ctx["H"]
    if cls in SOLDER_FAMILY:
        draw = ImageDraw.Draw(im); mdraw = ImageDraw.Draw(mask)
        cx, cy = ctx["cx"], ctx["cy"]
        bb = SOLDER_FAMILY[cls](draw, mdraw, cx, cy, ctx["cop"])
    elif cls == 5:  # oxidation_corrosion
        out = r_oxidation_corrosion(im, mask, ctx["cx"], ctx["cy"], ctx["cop"])
        if out is None:
            return None
        layer, alpha, bb = out
        im.paste(_soft_composite(im, layer, alpha, blur=1.4))
    elif cls == 6:  # trace_crack_open -- needs a real trace component
        comps = ctx["trace_comps"]
        if not comps:
            return None
        comp = random.choice(comps)
        bb = r_trace_crack_open(im, mask, comp, ctx["sub"])
    elif cls == 7:  # copper_short_bridge -- needs two nearby trace points
        comps = ctx["trace_comps"]
        if len(comps) < 1:
            return None
        c1 = random.choice(comps)
        p1 = c1["points"][random.randrange(len(c1["points"]))]
        cand = [c for c in comps if c is not c1]
        if cand and random.random() < 0.6:
            c2 = random.choice(cand); p2 = c2["points"][random.randrange(len(c2["points"]))]
        else:
            ang = c1["angle"] + random.choice([-1, 1]) * random.uniform(0.3, 0.9)
            d = random.uniform(12, 30)
            p2 = (p1[0] + d * math.cos(ang), p1[1] + d * math.sin(ang))
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 60:
            return None
        bb = r_copper_short_bridge(im, mask, p1, p2, ctx["cop"])
    elif cls == 8:  # missing_screw -- needs a detected screw location
        screws = ctx.get("screws") or []
        if not screws:
            return None
        screw = random.choice(screws)
        bb = r_missing_screw(im, mask, screw)
        if bb is None:
            return None
    elif cls == 9:  # coil_turn_defect -- needs a detected coil location
        coils = ctx.get("coils") or []
        if not coils:
            return None
        coil = random.choice(coils)
        bb = r_coil_turn_defect(im, mask, coil, ctx["cop"])
    else:
        return None
    x0, y0, x1, y1 = bb
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    im2 = im.filter(ImageFilter.GaussianBlur(0.5))
    im.paste(Image.composite(im2, im, mask.filter(ImageFilter.GaussianBlur(1))))
    return STYLE_TO_CLASS[cls], (x0, y0, x1, y1)


# ------------------------------------------------------------------ #
#  Standalone preview / self-test                                     #
# ------------------------------------------------------------------ #
def _pick_context(full, board_key=None):
    bbox, place = segment_board(full)
    x0, y0, x1, y1 = bbox
    base = full.crop((x0, y0, x1, y1)).convert("RGB")
    pm = place[y0:y1, x0:x1]
    arr = np.array(base)
    trace_mask, comps = detect_trace_pixels(arr, pm)
    dist = ndimage.distance_transform_edt(pm)
    sub, cop = sample_colors(arr, pm)
    # coils/screws (added after Antigravity's run ended): coil colour detection
    # needs the FULL board-crop area, not segment_board()'s narrow solder-bias
    # placement mask (see detect_coils() docstring -- that mask excluded every
    # real coil's pixels when tested). screws use the source filename directly
    # via the corner-position prior (see detect_screws()/SCREW_CORNER_REGIONS),
    # not a pixel mask at all.
    fg_mask = board_foreground_mask(arr)
    coils = detect_coils(arr, fg_mask)
    screws = detect_screws(arr, board_key, fg_mask=fg_mask) if board_key else []
    return base, pm, arr, trace_mask, comps, dist, sub, cop, coils, screws


def preview(n_per_class=3, out="results_v2/figures/_class_preview_v2.png"):
    import glob
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    # Iterates over STYLES (10 rendering variants), not CLASSES_V2 (6 merged
    # labels) -- ci is passed to inject_v2() as a STYLE id, same as generation
    # scripts do, so this must stay in style-space or it'll pass merged class
    # ids into inject_v2's style-keyed dispatch and render the wrong thing.
    fig, axes = plt.subplots(len(STYLES), n_per_class, figsize=(3.1 * n_per_class, 3.1 * len(STYLES)))
    for ci, style_name in enumerate(STYLES):
        cname = f"{style_name} -> {CLASSES_V2[STYLE_TO_CLASS[ci]]}"
        # solder-family classes only draw from boards visually confirmed to carry
        # real hand-solder work (BOARD_TRIAGE); trace/oxidation classes can use
        # any of the 15 real boards; screw/coil classes use their own verified
        # eligibility lists (see SCREW_ELIGIBLE / COIL_ELIGIBLE definitions).
        if ci == 8:
            pool = SCREW_ELIGIBLE
        elif ci == 9:
            pool = COIL_ELIGIBLE
        elif ci in SOLDER_FAMILY_IDS:
            pool = SOLDER_ELIGIBLE
        elif ci in (6, 7):
            pool = TRACE_ELIGIBLE
        else:
            pool = ALL_BOARDS
        srcs = [os.path.join(RF_TEST_DIR, fn) for fn in pool]
        shown = 0; attempts = 0
        while shown < n_per_class and attempts < 80:
            attempts += 1
            sp = random.choice(srcs)
            board_key = os.path.basename(sp)
            try:
                full = standardize(Image.open(sp))
            except Exception:
                continue
            base, pm, arr, trace_mask, comps, dist, sub, cop, coils, screws = _pick_context(full, board_key)
            im = base.copy(); mask = Image.new("L", im.size, 0)
            ctx = {"W": im.width, "H": im.height, "sub": sub, "cop": cop,
                   "trace_mask": trace_mask, "trace_comps": comps, "place_mask": pm, "dist": dist,
                   "coils": coils, "screws": screws}
            if ci in (6, 7):
                if not comps:
                    continue
                pt = comps[0]["mean"] if ci == 6 else comps[random.randrange(len(comps))]["points"][0]
                ctx["cx"], ctx["cy"] = float(pt[0]), float(pt[1])
            elif ci in (8, 9):
                pass   # r_missing_screw/r_coil_turn_defect take the whole screw/coil dict, not a point
            else:
                ys, xs = np.where(pm)
                if len(xs) == 0:
                    continue
                i = random.randrange(len(xs)); ctx["cx"], ctx["cy"] = float(xs[i]), float(ys[i])
            res = inject_v2(im, mask, ci, ctx)
            if res is None:
                continue
            cls, (x0, y0, x1, y1) = res
            cx0, cy0 = (x0 + x1) / 2, (y0 + y1) / 2
            pad = 55
            crop = im.crop((max(0, cx0 - pad), max(0, cy0 - pad), cx0 + pad, cy0 + pad))
            ax = axes[ci, shown] if n_per_class > 1 else axes[ci]
            ax.imshow(crop); ax.axis("off")
            src_name = os.path.splitext(os.path.basename(sp))[0]
            ax.set_title(f"{cname}  [{src_name}]" if shown == 0 else f"[{src_name}]", fontsize=9, loc="left")
            shown += 1
        if shown < n_per_class:
            print(f"WARNING: only found {shown}/{n_per_class} valid placements for {cname} "
                  f"(pool size={len(pool)} boards) -- with only RF_Test as source this can "
                  f"happen; consider loosening the relevant detector's thresholds.")
    os.makedirs(os.path.dirname(os.path.join(ROOT, out)), exist_ok=True)
    plt.tight_layout(); plt.savefig(os.path.join(ROOT, out), dpi=110, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    import sys
    if "--preview" in sys.argv:
        preview()
    else:
        print(f"{len(CLASSES_V2)} classes: {CLASSES_V2}")
        print("run with --preview to render a sanity-check grid")
