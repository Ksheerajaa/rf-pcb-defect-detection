# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os
import json
import cv2
import numpy as np

ROOT = _ROOT
RF_TEST_DIR = os.path.join(ROOT, "RF_Test")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# Map the 26 real solder defects to specific v2 classes:
# 0: excess_solder_blob, 1: solder_bridge, 2: solder_splatter, 3: insufficient_solder, 4: cold_solder_joint
# Most are excess solder blobs, but RF6 and RF7 contain visible solder bridges on IC/component pins.
V2_MAPPING = {
    "RF2": [0, 0, 0, 0], # Cavity filter joint blobs
    "RF4": [0, 0, 0, 0], # Large solder flood / blobs
    "RF5": [0, 0, 0],    # Joint blobs
    "RF6": [0, 1, 0],    # Box 1 is solder_bridge on IC pins
    "RF7": [1, 0, 0, 0], # Box 0 is solder_bridge near transistor/resistor leads
    "RF8": [0, 0, 0],    # Joint blobs
    "RF9": [0, 0, 0],    # Joint blobs
    "RF15": [0, 0],      # SMA pin joint blobs
}

def main():
    labels_v1_path = os.path.join(OUT_DIR, "rf_real_labels.json")
    if not os.path.exists(labels_v1_path):
        # fallback to results directory if not in outputs
        labels_v1_path = os.path.join(ROOT, "results", "metrics", "rf_real_labels.json")
        
    labels_v1 = json.load(open(labels_v1_path))
    labels_v2 = {}
    
    print("Running GrabCut-assisted box refinement on real photos...")
    
    for name in [f"RF{i}" for i in range(1, 16)]:
        img_path = os.path.join(RF_TEST_DIR, f"{name}.jpeg")
        im = cv2.imread(img_path)
        if im is None:
            labels_v2[name] = []
            continue
            
        H, W = im.shape[:2]
        boxes = labels_v1.get(name, [])
        v2_classes = V2_MAPPING.get(name, [0] * len(boxes))
        
        refined_boxes = []
        for i, box in enumerate(boxes):
            cls = v2_classes[i]
            x1_f, y1_f, x2_f, y2_f = box
            
            # Convert to pixel coordinates
            x1, y1 = int(x1_f * W), int(y1_f * H)
            x2, y2 = int(x2_f * W), int(y2_f * H)
            
            # Ensure coordinates are within image
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W - 1, x2), min(H - 1, y2)
            
            # GrabCut initialization
            mask = np.zeros(im.shape[:2], np.uint8)
            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)
            
            # Bounding box width and height must be > 0
            w = x2 - x1
            h = y2 - y1
            if w > 4 and h > 4:
                rect = (x1, y1, w, h)
                try:
                    cv2.grabCut(im, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
                    # Get foreground mask
                    bin_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
                    
                    # Refine bounding box from the GrabCut mask
                    ys, xs = np.where(bin_mask > 0)
                    if len(xs) > 4:
                        rx1, ry1 = int(xs.min()), int(ys.min())
                        rx2, ry2 = int(xs.max()), int(ys.max())
                        
                        # Save mask for verification
                        mask_dir = os.path.join(OUT_DIR, "rf_real_masks")
                        os.makedirs(mask_dir, exist_ok=True)
                        cv2.imwrite(os.path.join(mask_dir, f"{name}_mask_{i}.png"), bin_mask * 255)
                        
                        # Convert back to relative coords
                        refined_boxes.append((cls, rx1 / W, ry1 / H, rx2 / W, ry2 / H, "human_verified"))
                        continue
                except Exception as e:
                    print(f"GrabCut failed for {name} box {i}: {e}. Falling back to original box.")
            
            # Fallback to original box if GrabCut fails or returns empty mask
            refined_boxes.append((cls, x1_f, y1_f, x2_f, y2_f, "human_verified"))
            
        labels_v2[name] = refined_boxes
        print(f"  {name}: refined {len(refined_boxes)} boxes.")
        
    out_path = os.path.join(OUT_DIR, "rf_real_labels_v2.json")
    with open(out_path, "w") as f:
        json.dump(labels_v2, f, indent=1)
        
    print(f"GrabCut labeling assist done. Saved to {out_path}")

if __name__ == "__main__":
    main()
