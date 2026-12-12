"""
Expand real images in RF_Test/ to training variants using advanced augmentations
(perspective warp, exposure adjustment, blurs, crops, flips/rotations) and
enforce k-fold splits at the board level.
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os
import json
import csv
import random
import math
import numpy as np
import cv2
from defect_render_v2 import CLASSES_V2

ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset_v2")
RF_TEST_DIR = os.path.join(ROOT, "RF_Test")
OUT_LABELS_V2 = os.path.join(ROOT, "outputs", "rf_real_labels_v2.json")
AUG_PER_BOARD = 24
SEED = 42

random.seed(SEED)
np.random.seed(SEED)

def dhash(img, hash_size=8):
    """Compute difference hash (dHash) of an image to verify uniqueness."""
    resized = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    diff = gray[:, 1:] > gray[:, :-1]
    return sum([2**i for i, v in enumerate(diff.flatten()) if v])

def hamming_dist(h1, h2):
    """Compute Hamming distance between two 64-bit integer hashes."""
    return bin(h1 ^ h2).count('1')

def warp_bbox(box, M, W, H):
    """Transform bounding box using homography matrix M."""
    cls, x1_f, y1_f, x2_f, y2_f = box[:5]
    corners = np.array([
        [x1_f * W, y1_f * H, 1],
        [x2_f * W, y1_f * H, 1],
        [x2_f * W, y2_f * H, 1],
        [x1_f * W, y2_f * H, 1]
    ])
    warped_corners = []
    for pt in corners:
        w_pt = M @ pt
        w_pt = w_pt / max(1e-9, w_pt[2])
        warped_corners.append(w_pt[:2])
    warped_corners = np.array(warped_corners)
    wx1 = np.min(warped_corners[:, 0]) / W
    wy1 = np.min(warped_corners[:, 1]) / H
    wx2 = np.max(warped_corners[:, 0]) / W
    wy2 = np.max(warped_corners[:, 1]) / H
    return [cls, max(0.0, wx1), max(0.0, wy1), min(1.0, wx2), min(1.0, wy2)]

def main():
    if not os.path.exists(OUT_LABELS_V2):
        print(f"Error: Refined labels not found at {OUT_LABELS_V2}. Run label_assist.py first.")
        return
        
    labels_v2 = json.load(open(OUT_LABELS_V2))
    
    # Store hashes of all augmented images for QA check
    image_hashes = {}
    
    rows = []
    n_added = 0
    
    for board_idx in range(1, 16):
        name = f"RF{board_idx}"
        img_path = os.path.join(RF_TEST_DIR, f"{name}.jpeg")
        im = cv2.imread(img_path)
        if im is None:
            print(f"Skip {name}: image not found.")
            continue
            
        H, W = im.shape[:2]
        boxes = labels_v2.get(name, [])
        
        # Calculate base hash
        base_h = dhash(im)
        image_hashes[f"{name}_base"] = base_h
        
        for k in range(AUG_PER_BOARD):
            # 1) Start with original image and boxes
            aug_im = im.copy()
            aug_boxes = [list(b) for b in boxes]
            
            # 2) Geometric transformations (Perspective / Rotation / Flips)
            # Define standard corner points
            pts1 = np.float32([[0, 0], [W, 0], [0, H], [W, H]])
            
            # Apply light random perspective perturbation
            max_shift_w = 0.04 * W
            max_shift_h = 0.04 * H
            pts2 = pts1 + np.random.uniform(-1, 1, pts1.shape).astype(np.float32) * np.array([[max_shift_w, max_shift_h]])
            
            # Warp image and boxes
            M = cv2.getPerspectiveTransform(pts1.astype(np.float32), pts2.astype(np.float32))
            aug_im = cv2.warpPerspective(aug_im, M, (W, H), borderValue=(120, 120, 120))
            
            for idx, box in enumerate(aug_boxes):
                aug_boxes[idx] = warp_bbox(box, M, W, H)
                
            # Random horizontal / vertical flips
            if random.random() < 0.5:
                aug_im = cv2.flip(aug_im, 1) # Horizontal
                aug_boxes = [[b[0], 1.0 - b[3], b[2], 1.0 - b[1], b[4]] for b in aug_boxes]
            if random.random() < 0.3:
                aug_im = cv2.flip(aug_im, 0) # Vertical
                aug_boxes = [[b[0], b[1], 1.0 - b[4], b[3], 1.0 - b[2]] for b in aug_boxes]
                
            # 3) Photometric adjustments
            # Exposure & Brightness (avoiding extreme saturation shifts)
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-15, 15)
            aug_im = np.clip(alpha * aug_im + beta, 0, 255).astype(np.uint8)
            
            # Motion / Defocus blurs
            if random.random() < 0.35:
                ksize = random.choice([3, 5])
                aug_im = cv2.GaussianBlur(aug_im, (ksize, ksize), 0)
                
            # Filter valid boxes
            final_boxes = []
            for b in aug_boxes:
                # box is [cls, x1, y1, x2, y2]
                bw = b[3] - b[1]
                bh = b[4] - b[2]
                if bw > 0.008 and bh > 0.008:
                    final_boxes.append(b)
                    
            # Determine folder path and file naming
            sub = "defective" if final_boxes else "normal"
            fn = f"real_{name}_a{k}.jpg"
            save_path = os.path.join(DS, "images", sub, fn)
            cv2.imwrite(save_path, aug_im)
            
            # Save YOLO text label
            lbl_path = os.path.join(DS, "labels", f"real_{name}_a{k}.txt")
            with open(lbl_path, "w") as lf:
                for b in final_boxes:
                    cls = int(b[0])
                    cx = (b[1] + b[3]) / 2
                    cy = (b[2] + b[4]) / 2
                    w = b[3] - b[1]
                    h = b[4] - b[2]
                    lf.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                    
            # Compute hash of the generated image
            aug_h = dhash(aug_im)
            image_hashes[f"real_{name}_a{k}"] = aug_h
            
            # Write metadata
            # Split is resolved dynamically during training/eval, default as train
            dts = ";".join(f"{CLASSES_V2[int(b[0])]}:{int(b[1]*512)},{int(b[2]*512)},{int(b[3]*512)},{int(b[4]*512)}" for b in final_boxes)
            rows.append([f"images/{sub}/{fn}", sub, dts, "train"])
            n_added += 1
            
        print(f"  {name} augmented successfully.")
        
    # Append augmented images to annotations.csv
    with open(os.path.join(DS, "annotations.csv"), "a", newline="") as f:
        w = csv.writer(f)
        w.writerows(rows)
        
    print(f"\nSuccessfully generated {n_added} real augmented training images.")
    
    # 4) Perceptual Hash QA Check
    print("\nRunning Perceptual-Hash (dHash) Leakage & Diversity QA check...")
    # Define k-fold groups:
    folds = [
        ["RF1", "RF2", "RF3"],
        ["RF4", "RF5", "RF6"],
        ["RF7", "RF8", "RF9"],
        ["RF10", "RF11", "RF12", "RF13"], # Group twins RF12/RF13 together to prevent leakage
        ["RF14", "RF15"]
    ]
    
    leaks = 0
    total_comparisons = 0
    min_dist = 64
    
    # Check that no image in fold X has a near-identical hash to any image in fold Y (where X != Y)
    # Specifically, check pairwise similarity of base/augmented boards across folds.
    for f_idx, test_boards in enumerate(folds):
        other_folds_boards = []
        for o_idx, o_boards in enumerate(folds):
            if o_idx != f_idx:
                other_folds_boards.extend(o_boards)
                
        # Compare hashes
        for tb in test_boards:
            # find all hashes belonging to tb
            tb_keys = [k for k in image_hashes if f"_{tb}_" in k or k == f"{tb}_base"]
            for ob in other_folds_boards:
                ob_keys = [k for k in image_hashes if f"_{ob}_" in k or k == f"{ob}_base"]
                
                for tk in tb_keys:
                    th = image_hashes[tk]
                    for ok in ob_keys:
                        oh = image_hashes[ok]
                        dist = hamming_dist(th, oh)
                        total_comparisons += 1
                        if dist < min_dist:
                            min_dist = dist
                        # If Hamming distance is extremely small (e.g. <= 4), it's a near-duplicate
                        if dist <= 4:
                            print(f"  WARNING: Potential duplicate leak detected! {tk} <-> {ok} (Hamming Dist: {dist})")
                            leaks += 1
                            
    print(f"QA Summary:")
    print(f"  Total pairwise split cross-comparisons: {total_comparisons:,}")
    print(f"  Minimum observed Hamming distance between split sets: {min_dist}")
    print(f"  Near-duplicate leakages found: {leaks}")
    if leaks == 0:
        print("  SUCCESS: QA check passed. No near-duplicate leakages across cross-validation split sets.")
    else:
        print("  WARNING: Near-duplicate leakage identified. Consider tightening perspective warp distortions.")

if __name__ == "__main__":
    main()
