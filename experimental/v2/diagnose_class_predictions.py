"""
Diagnostic for classes stuck at (or near) exactly 0.000 mAP@50 despite fixes
that should have helped (box-size fix, solder-class merge). Distinguishes two
very different failure modes that look identical in eval_kfold.py's summary
table but need completely different fixes:

  (a) "model never fires" -- the network's output confidence for this class
      never rises above the eval threshold (0.05) anywhere in the validation
      set, regardless of location. Symptom of severe class-imbalance/training
      signal starvation, not a geometry or labeling problem.
  (b) "model fires but misses" -- confidence is reasonable but boxes never
      land close enough to GT (IoU) to count as a match. Symptom of a
      localization/assignment problem, possibly related to how thin rotated
      shapes are represented as axis-aligned boxes.

Prints, per class: how many validation images have a GT box, the single
HIGHEST confidence this class ever received anywhere in the validation set,
how many predictions exist at all at a very low threshold (0.01), and for the
best-confidence prediction, its IoU against the nearest real GT box of the
same class (0 if none nearby) so you can see whether it's a location miss or
a confidence collapse.

Usage:
  python diagnose_class_predictions.py --fold 0
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, csv, argparse
import numpy as np

import yolov8_torch as y8

ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset_v2")
CLASSES = open(os.path.join(DS, "classes.txt")).read().split()
NC = len(CLASSES)


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--imgsz", type=int, default=512)
    args = ap.parse_args()

    import torch
    from PIL import Image

    y8.NC = NC
    weights_path = os.path.join(ROOT, "runs_rf_v2", f"fold{args.fold}", "best.pt")
    print(f"loading {weights_path}")
    model = y8.YOLOv8(nc=NC).to(y8.DEVICE)
    sd = torch.load(weights_path, map_location=y8.DEVICE)
    try:
        model.load_state_dict(sd)
    except RuntimeError as e:
        print(f"\n*** load_state_dict FAILED: {e}\n"
              f"*** This means best.pt was trained with a DIFFERENT nc than classes.txt's "
              f"current {NC} classes -- i.e. you're evaluating a checkpoint from BEFORE the "
              f"solder-class merge / size fix. Retrain this fold first, this diagnostic can't "
              f"proceed with a mismatched checkpoint.")
        return
    model.eval()

    ann_csv = os.path.join(DS, f"annotations_fold{args.fold}.csv")
    val = [r["filepath"] for r in csv.DictReader(open(ann_csv)) if r["split"] == "val"]

    # per-class: max confidence ever seen (at ANY location), count of predictions
    # at a very low threshold, and (for the highest-confidence pred) its IoU
    # against the nearest same-class GT box anywhere in that image
    max_conf = {c: 0.0 for c in range(NC)}
    max_conf_info = {c: None for c in range(NC)}
    n_preds_low_thr = {c: 0 for c in range(NC)}
    n_gt_images = {c: 0 for c in range(NC)}

    for fp in val:
        im = Image.open(os.path.join(DS, fp)).convert("RGB").resize((args.imgsz, args.imgsz))
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(y8.DEVICE)
        with torch.no_grad():
            dets = y8.infer(model, x, conf=0.01, iou=0.45)[0]   # very low conf floor for this diagnostic

        lp = os.path.splitext(os.path.join(DS, fp).replace("images/normal", "labels")
                               .replace("images/defective", "labels"))[0] + ".txt"
        gts_by_class = {}
        if os.path.exists(lp):
            for ln in open(lp):
                if not ln.strip():
                    continue
                c, cx, cy, w, h = map(float, ln.split())
                c = int(c)
                box = [(cx - w / 2) * args.imgsz, (cy - h / 2) * args.imgsz,
                       (cx + w / 2) * args.imgsz, (cy + h / 2) * args.imgsz]
                gts_by_class.setdefault(c, []).append(box)
                n_gt_images[c] += 1

        for ci, sc, x1, y1, x2, y2 in dets:
            n_preds_low_thr[ci] += 1
            if sc > max_conf[ci]:
                gt_here = gts_by_class.get(ci, [])
                best_iou = max((iou([x1, y1, x2, y2], g) for g in gt_here), default=0.0)
                max_conf[ci] = sc
                max_conf_info[ci] = (fp, best_iou, len(gt_here))

    print(f"\n{'class':<20} {'n_gt_boxes(val)':>15} {'n_preds@conf>0.01':>18} "
          f"{'MAX confidence ever':>20} {'IoU of that best-conf pred':>27}")
    for c in range(NC):
        info = max_conf_info[c]
        iou_str = f"{info[1]:.2f} (vs {info[2]} GT in that img)" if info else "n/a (never fired)"
        print(f"{CLASSES[c]:<20} {n_gt_images[c]:>15} {n_preds_low_thr[c]:>18} "
              f"{max_conf[c]:>20.4f} {iou_str:>27}")

    print("\nHow to read this:")
    print("  - MAX confidence ever < ~0.05 (the eval threshold) for a class with real GT boxes")
    print("    present -> the model essentially never fires for this class at all. That's a")
    print("    training-signal problem (likely needs stronger class reweighting or more/cleaner")
    print("    positive examples), not a box-size or labeling bug -- both of which are already fixed.")
    print("  - MAX confidence reasonably high (>0.2-0.3) but IoU of that prediction is low (<0.3)")
    print("    -> the model IS trying to predict this class, just not localizing it correctly.")
    print("    Different problem, different fix (likely the assigner/geometry, not confidence).")


if __name__ == "__main__":
    main()
