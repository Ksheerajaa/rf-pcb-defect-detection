"""
Build the synthetic RF-PCB defect dataset (v2) using the photorealistic renderers
from defect_render_v2.py. 

Sourced EXCLUSIVELY from the 15 RF_Test board images. No web-scraped images allowed.
Outputs are namespaced under rf_pcb_dataset_v2/.
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os
import glob
import csv
import random
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import utilities from v1 and v2 files
from build_rf_dataset import standardize, segment_board, sample_colors, paired_aug, rot_rect, jit
from defect_render_v2 import (inject_v2, CLASSES_V2, STYLES, STYLE_TO_CLASS, BOARD_TRIAGE, TRACE_ELIGIBLE,
                              detect_trace_pixels, SCREW_ELIGIBLE, COIL_ELIGIBLE,
                              detect_screws, detect_coils, board_foreground_mask)

ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset_v2")
RF_TEST_DIR = os.path.join(ROOT, "RF_Test")
SEED = 42
MAX_SIDE = 1024
NORMAL_AUG = 6
DEFECT_PER_SRC = 24

random.seed(SEED)
np.random.seed(SEED)

def main():
    # Setup directories
    for sub in ["images/normal", "images/defective", "masks", "labels"]:
        os.makedirs(os.path.join(DS, sub), exist_ok=True)
        
    sources = sorted(glob.glob(os.path.join(RF_TEST_DIR, "*.jpeg")))
    print(f"Orchestrating dataset synthesis from {len(sources)} real RF_Test boards...")
    
    # Track class counts for dynamic balancing
    # tracks FINAL (merged) class ids, since that's what inject_v2() actually
    # returns and what the end-of-run summary reports
    class_counts = {c: 0 for c in range(len(CLASSES_V2))}
    
    solder_eligible = [os.path.basename(f) for f in sources if BOARD_TRIAGE[os.path.splitext(os.path.basename(f))[0]] in ("soldered", "mixed")]
    trace_eligible = TRACE_ELIGIBLE
    screw_eligible = SCREW_ELIGIBLE   # classes 8/9 added after Antigravity's run ended
    coil_eligible = COIL_ELIGIBLE
    
    rows = []
    n_norm = n_def = 0
    
    for si, sp in enumerate(sources):
        fn_base = os.path.basename(sp)
        board_name = os.path.splitext(fn_base)[0]
        try:
            full = standardize(Image.open(sp))
        except Exception as e:
            print(f"Skip {sp}: {e}")
            continue
            
        bbox, place = segment_board(full)
        x0, y0, x1, y1 = bbox
        base = full.crop((x0, y0, x1, y1))
        pmask = Image.fromarray((place[y0:y1, x0:x1].astype(np.uint8) * 255)).convert("L")
        parr0 = np.array(base)
        on = np.array(pmask) > 127
        fillc = tuple(int(c) for c in parr0[on].mean(0)) if on.any() else (150, 150, 150)

        # NOTE: a background-cleanup step lived here briefly (using
        # board_foreground_mask() to flatten rotated-board corner leakage to
        # fillc) but was REVERTED -- confirmed via direct inspection of
        # generated images that board_foreground_mask() classifies the large
        # majority of the real board as "off-board" on this crop's geometry,
        # painting over almost all real board content (traces, pads, chips)
        # and leaving only a thin sliver of texture at one edge. That caused a
        # total training collapse (0.000 mAP across every class, every fold).
        # The original minor cosmetic issue this was meant to fix (small
        # background wedges in the corners of rotated-board crops) was never
        # actually confirmed to hurt anything -- not worth revisiting without
        # a much more careful, visually-verified mask first.
        tag = f"src_{board_name}"
        
        # 1) Generate normal augmented images
        for v in range(NORMAL_AUG):
            im, _ = paired_aug(base, pmask, fillc, identity=(v == 0))
            fn = f"{tag}_n{v}.jpg"
            im.save(os.path.join(DS, "images/normal", fn), quality=92)
            # Default split is train, but we will define cross-validation k-fold split later
            rows.append([f"images/normal/{fn}", "normal", "", "train"])
            n_norm += 1
            
        # 2) Generate defective images
        for k in range(DEFECT_PER_SRC):
            im, pm = paired_aug(base, pmask, fillc)
            W, H = im.size
            parr = np.array(im)
            pa = np.array(pm) > 127
            ys, xs = np.where(pa)
            
            if len(xs) < 50: # placement area vanished -> fallback
                pa = np.zeros((H, W), bool)
                mx, my = int(0.15 * W), int(0.15 * H)
                pa[my:H - my, mx:W - mx] = True
                ys, xs = np.where(pa)
                
            sub_col, cop_col = sample_colors(parr, pa)
            trace_mask, comps = detect_trace_pixels(parr, pa)
            
            mask = Image.new("L", (W, H), 0)
            # coils/screws detected fresh per augmented variant, same as trace_mask/comps
            # above -- geometric augmentation shifts their pixel positions each time.
            # MUST use board_foreground_mask(), not a bare np.ones(...) or the narrow
            # placement mask `pa` -- confirmed by direct test that paired_aug()'s
            # rotation exposes background wedges at the frame corners, and either of
            # those alternatives lets defects land off-board (100% of screw placements,
            # ~40% of coil placements in a 12-trial check before this fix).
            fg_mask = board_foreground_mask(parr)
            coils = detect_coils(parr, fg_mask) if fn_base in coil_eligible else []
            screws = detect_screws(parr, fn_base, fg_mask=fg_mask) if fn_base in screw_eligible else []
            ctx = {
                "W": W, "H": H, "sub": sub_col, "cop": cop_col,
                "trace_mask": trace_mask, "trace_comps": comps, "place_mask": pa,
                "coils": coils, "screws": screws
            }
            
            # Determine eligible STYLES for this specific board (STYLES, not
            # CLASSES_V2 -- these ids get passed straight into inject_v2()'s
            # style-keyed dispatch; CLASSES_V2 is the smaller, MERGED label
            # space inject_v2() maps its result into on the way out. Using
            # CLASSES_V2's length/ids here would pass merged class ids into a
            # style-keyed dispatch and render the wrong defect type).
            eligible_classes = []
            for c in range(len(STYLES)):
                is_solder = c in (0, 1, 2, 3, 4)
                is_trace = c in (6, 7)
                is_screw = c == 8
                is_coil = c == 9
                if is_solder and (fn_base not in solder_eligible):
                    continue
                if is_trace and (fn_base not in trace_eligible):
                    continue
                if is_screw and not screws:
                    continue
                if is_coil and not coils:
                    continue
                eligible_classes.append(c)
                
            if not eligible_classes:
                eligible_classes = [5] # fallback to oxidation/corrosion
                
            labels = []
            num_defects = random.randint(1, 4)
            for _ in range(num_defects):
                # Class selection: bias towards classes with lower current counts.
                # `eligible_classes` holds STYLE ids (0-9, the dispatch space),
                # but `class_counts` is keyed by MERGED class ids (0-5, since
                # that's what inject_v2() actually returns and increments at
                # line ~189) -- must translate through STYLE_TO_CLASS before
                # indexing, or this KeyErrors the moment eligible_classes
                # contains any style id >= len(CLASSES_V2) (e.g. style 6
                # trace_crack_open, which merges to class 2).
                weights = [1.0 / (class_counts[STYLE_TO_CLASS[c]] + 1.0) for c in eligible_classes]
                w_sum = sum(weights)
                weights = [w / w_sum for w in weights]
                cls = int(np.random.choice(eligible_classes, p=weights))
                
                # Biasing placement
                if cls in (6, 7):
                    # trace family needs trace points
                    if not comps:
                        continue
                    pt = comps[random.randrange(len(comps))]["mean"] if cls == 6 else comps[random.randrange(len(comps))]["points"][0]
                    ctx["cx"], ctx["cy"] = float(pt[0]), float(pt[1])
                elif cls in (8, 9):
                    pass   # r_missing_screw/r_coil_turn_defect read ctx["screws"]/ctx["coils"] directly, no cx/cy needed
                else:
                    # solder/oxidation can sit anywhere on placement mask
                    i = random.randrange(len(xs))
                    ctx["cx"], ctx["cy"] = float(xs[i]), float(ys[i])
                    
                ctx["dist"] = ndimage.distance_transform_edt(pa)
                
                res = inject_v2(im, mask, cls, ctx)
                if res is not None:
                    c_out, (bx0, by0, bx1, by1) = res
                    labels.append((c_out, bx0, by0, bx1, by1))
                    class_counts[c_out] += 1
                    
            fn = f"{tag}_d{k}.jpg"
            im.save(os.path.join(DS, "images/defective", fn), quality=92)
            mask.save(os.path.join(DS, "masks", f"{tag}_d{k}.png"))
            
            with open(os.path.join(DS, "labels", f"{tag}_d{k}.txt"), "w") as lf:
                for cls, a0, b0, a1, b1 in labels:
                    lf.write(f"{cls} {((a0+a1)/2)/W:.6f} {((b0+b1)/2)/H:.6f} {(a1-a0)/W:.6f} {(b1-b0)/H:.6f}\n")
                    
            dts = ";".join(f"{CLASSES_V2[c]}:{int(a0)},{int(b0)},{int(a1)},{int(b1)}" for c, a0, b0, a1, b1 in labels)
            rows.append([f"images/defective/{fn}", "defective", dts, "train"])
            n_def += 1
            
        print(f"  [{si+1}/{len(sources)}] {board_name} done")
        
    with open(os.path.join(DS, "annotations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "label", "defects", "split"])
        w.writerows(rows)
        
    with open(os.path.join(DS, "classes.txt"), "w") as f:
        f.write("\n".join(CLASSES_V2) + "\n")
        
    print(f"\nSynthetic dataset built. Normal={n_norm}, Defective={n_def}. Total={n_norm+n_def}")
    print("Class distribution of injected defects:")
    for c, count in class_counts.items():
        print(f"  Class {c} ({CLASSES_V2[c]}): {count}")
        
    # Generate ablation figures and full grid previews
    generate_ablation_figure()
    generate_full_preview()

def generate_ablation_figure():
    """Generates the side-by-side v1 flat-primitive vs v2 photorealistic render ablation."""
    print("Generating ablation figure...")
    sp = os.path.join(RF_TEST_DIR, "RF4.jpeg")
    full = standardize(Image.open(sp))
    bbox, place = segment_board(full)
    x0, y0, x1, y1 = bbox
    base = full.crop((x0, y0, x1, y1))
    pm = place[y0:y1, x0:x1]
    
    # Find a trace component on RF4
    arr = np.array(base)
    trace_mask, comps = detect_trace_pixels(arr, pm)
    sub, cop = sample_colors(arr, pm)
    
    # We will demonstrate 3 classes:
    # 1. open_circuit (v1) vs trace_crack_open (v2)
    # 2. short (v1) vs copper_short_bridge (v2)
    # 3. spurious_copper (v1) vs oxidation_corrosion (v2)
    fig, axes = plt.subplots(3, 2, figsize=(8, 12))
    
    # Let's seed for reproducibility
    random.seed(99)
    np.random.seed(99)
    
    # Case 1: Trace Crack / Open
    comp = comps[0]
    cx, cy = float(comp["mean"][0]), float(comp["mean"][1])
    
    # Draw v1 open_circuit (flat cyan bar)
    im_v1 = base.copy()
    draw_v1 = ImageDraw.Draw(im_v1)
    pts = rot_rect(cx, cy, 45, 4, comp["angle"])
    draw_v1.polygon(pts, fill=(140, 210, 224)) # v1 cyan open_circuit color
    
    # Draw v2 trace_crack_open
    im_v2 = base.copy()
    mask_v2 = Image.new("L", im_v2.size, 0)
    ctx = {"W": im_v2.width, "H": im_v2.height, "sub": sub, "cop": cop,
           "trace_mask": trace_mask, "trace_comps": [comp], "place_mask": pm, "dist": ndimage.distance_transform_edt(pm)}
    inject_v2(im_v2, mask_v2, 6, ctx) # class 6 = trace_crack_open
    
    pad = 45
    crop1_v1 = im_v1.crop((cx-pad, cy-pad, cx+pad, cy+pad))
    crop1_v2 = im_v2.crop((cx-pad, cy-pad, cx+pad, cy+pad))
    
    axes[0, 0].imshow(crop1_v1); axes[0, 0].set_title("v1: Flat open_circuit (Cyan)", fontsize=10)
    axes[0, 1].imshow(crop1_v2); axes[0, 1].set_title("v2: Realistic trace_crack_open", fontsize=10)
    
    # Case 2: Short Bridge
    c1 = comps[0]
    p1 = c1["points"][len(c1["points"])//3]
    p2 = (p1[0] + 20 * math.cos(c1["angle"] + 0.5), p1[1] + 20 * math.sin(c1["angle"] + 0.5))
    cx2, cy2 = (p1[0]+p2[0])/2, (p1[1]+p2[1])/2
    
    # Draw v1 short (flat silver bar)
    im_v1 = base.copy()
    draw_v1 = ImageDraw.Draw(im_v1)
    pts = rot_rect(cx2, cy2, 22, 4, c1["angle"] + 0.5)
    draw_v1.polygon(pts, fill=(206, 208, 214)) # v1 silver short color
    
    # Draw v2 copper_short_bridge
    im_v2 = base.copy()
    mask_v2 = Image.new("L", im_v2.size, 0)
    # simulate bridge between p1 and p2
    from defect_render_v2 import r_copper_short_bridge
    r_copper_short_bridge(im_v2, mask_v2, p1, p2, cop)
    
    crop2_v1 = im_v1.crop((cx2-pad, cy2-pad, cx2+pad, cy2+pad))
    crop2_v2 = im_v2.crop((cx2-pad, cy2-pad, cx2+pad, cy2+pad))
    
    axes[1, 0].imshow(crop2_v1); axes[1, 0].set_title("v1: Flat short (Silver)", fontsize=10)
    axes[1, 1].imshow(crop2_v2); axes[1, 1].set_title("v2: Realistic copper_short_bridge", fontsize=10)
    
    # Case 3: Spurious Copper vs Oxidation/Corrosion
    ys, xs = np.where(pm)
    i = random.randrange(len(xs))
    cx3, cy3 = float(xs[i]), float(ys[i])
    
    # Draw v1 spurious_copper (flat green blob)
    im_v1 = base.copy()
    draw_v1 = ImageDraw.Draw(im_v1)
    poly = []
    for k in range(12):
        a = 2*math.pi*k/12; rr = 12*random.uniform(0.6, 1.2)
        poly.append((cx3 + rr*math.cos(a), cy3 + rr*math.sin(a)))
    draw_v1.polygon(poly, fill=(150, 176, 104)) # v1 green spurious_copper color
    
    # Draw v2 oxidation_corrosion
    im_v2 = base.copy()
    mask_v2 = Image.new("L", im_v2.size, 0)
    ctx3 = {"W": im_v2.width, "H": im_v2.height, "sub": sub, "cop": cop,
            "trace_mask": trace_mask, "trace_comps": comps, "place_mask": pm, "dist": ndimage.distance_transform_edt(pm),
            "cx": cx3, "cy": cy3}
    inject_v2(im_v2, mask_v2, 5, ctx3) # class 5 = oxidation_corrosion
    
    crop3_v1 = im_v1.crop((cx3-pad, cy3-pad, cx3+pad, cy3+pad))
    crop3_v2 = im_v2.crop((cx3-pad, cy3-pad, cx3+pad, cy3+pad))
    
    axes[2, 0].imshow(crop3_v1); axes[2, 0].set_title("v1: Flat spurious_copper (Green)", fontsize=10)
    axes[2, 1].imshow(crop3_v2); axes[2, 1].set_title("v2: Realistic oxidation_corrosion", fontsize=10)
    
    for ax in axes.ravel():
        ax.axis("off")
        
    plt.tight_layout()
    ablation_path = os.path.join(ROOT, "results_v2", "figures", "rendering_ablation.png")
    plt.savefig(ablation_path, dpi=120)
    plt.close()
    print(f"Saved rendering ablation figure to {ablation_path}")

def generate_full_preview():
    """Generates a larger visual preview grid of v2 defects."""
    print("Generating full v2 taxonomy preview grid...")
    from defect_render_v2 import preview
    preview(n_per_class=4, out="results_v2/figures/_class_preview_v2_full.png")

if __name__ == "__main__":
    main()
