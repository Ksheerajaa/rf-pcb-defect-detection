"""
Adds missing_screw (class 8) and coil_turn_defect (class 9) to the EXISTING
rf_pcb_dataset_v2/ built by build_rf_dataset_v2.py -- does NOT regenerate the
810 images already there (552 defective + 258 normal, classes 0-7), appends
new images/labels/masks alongside them and adds new rows to annotations.csv.

Why a separate script instead of rerunning build_rf_dataset_v2.py: that would
regenerate all 810 existing images from the same RNG seed and *should*
reproduce them identically, but there's no reason to take that risk (re-running
a fresh full build could shift something subtly, and you'd have to re-verify
the existing 8 classes for no benefit) when the actual task is just "add the
two new classes". build_rf_dataset_v2.py's eligibility/placement logic was
still fixed to handle classes 8/9 correctly (see its diff) so a FUTURE full
rebuild-from-scratch will produce a proper 10-class dataset in one pass -- this
script is for extending what you already have, right now.

Sourced from SCREW_ELIGIBLE / COIL_ELIGIBLE boards only (RF4-RF9 for both, see
defect_render_v2.py for why). Each new image contains ONLY classes 8/9 (never
mixed with classes 0-7), so the addition is cleanly attributable and doesn't
touch the class balance of what's already there.

IMPORTANT: run make_kfold_splits.py again after this -- annotations.csv has
new rows, so any existing annotations_fold*.csv files are now stale.

Usage:
  python extend_dataset_v2_screws_coils.py
  python extend_dataset_v2_screws_coils.py --per-board 16
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, csv, random, argparse
import numpy as np
from PIL import Image
from scipy import ndimage

from build_rf_dataset import standardize, segment_board, sample_colors, paired_aug
from defect_render_v2 import (inject_v2, CLASSES_V2, SCREW_ELIGIBLE, COIL_ELIGIBLE,
                               detect_screws, detect_coils, board_foreground_mask)

ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset_v2")
RF_TEST_DIR = os.path.join(ROOT, "RF_Test")
SEED = 43   # different from build_rf_dataset_v2.py's SEED=42 -- this is an independent,
            # additive run, not a re-derivation of the same sequence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-board", type=int, default=16,
                     help="new defective images to generate per eligible board")
    args = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED)

    for sub in ["images/defective", "masks", "labels"]:
        os.makedirs(os.path.join(DS, sub), exist_ok=True)

    ann_path = os.path.join(DS, "annotations.csv")
    existing_rows = list(csv.DictReader(open(ann_path)))
    existing_files = {r["filepath"] for r in existing_rows}
    print(f"existing dataset: {len(existing_rows)} rows")

    boards = sorted(set(SCREW_ELIGIBLE) | set(COIL_ELIGIBLE))
    print(f"extending from {len(boards)} boards: {boards}")

    new_rows = []
    class_counts = {8: 0, 9: 0}
    for board_fn in boards:
        sp = os.path.join(RF_TEST_DIR, board_fn)
        board_name = os.path.splitext(board_fn)[0]
        full = standardize(Image.open(sp))
        bbox, place = segment_board(full)
        x0, y0, x1, y1 = bbox
        base = full.crop((x0, y0, x1, y1))
        pmask = Image.fromarray((place[y0:y1, x0:x1].astype(np.uint8) * 255)).convert("L")
        parr0 = np.array(base)
        on = np.array(pmask) > 127
        fillc = tuple(int(c) for c in parr0[on].mean(0)) if on.any() else (150, 150, 150)
        tag = f"src_{board_name}_ext"

        wants_screw = board_fn in SCREW_ELIGIBLE
        wants_coil = board_fn in COIL_ELIGIBLE
        made = 0
        for k in range(args.per_board):
            im, pm = paired_aug(base, pmask, fillc)
            W, H = im.size
            parr = np.array(im)
            pa = np.array(pm) > 127
            # board_foreground_mask(), not np.ones(...) -- see build_rf_dataset_v2.py's
            # matching comment; confirmed by direct test that rotation exposes
            # background wedges at the corners and either np.ones(...) or the narrow
            # placement mask `pa` let defects land off-board.
            fg_mask = board_foreground_mask(parr)

            screws = detect_screws(parr, board_fn, fg_mask=fg_mask) if wants_screw else []
            coils = detect_coils(parr, fg_mask) if wants_coil else []
            if not screws and not coils:
                continue   # augmentation this round moved things out of frame -- skip, don't force it

            mask = Image.new("L", (W, H), 0)
            ctx = {"W": W, "H": H, "sub": (150, 150, 150), "cop": (150, 150, 150),
                   "trace_mask": None, "trace_comps": [], "place_mask": pa,
                   "coils": coils, "screws": screws}
            sub_col, cop_col = sample_colors(parr, pa)
            ctx["sub"], ctx["cop"] = sub_col, cop_col

            labels = []
            # 1-2 defects per image, drawn from whichever of {8, 9} this board supports
            avail = ([8] if screws else []) + ([9] if coils else [])
            n_defects = random.randint(1, min(2, len(avail)) if avail else 0)
            chosen = random.sample(avail, k=min(n_defects, len(avail))) if n_defects else []
            for cls in chosen:
                res = inject_v2(im, mask, cls, ctx)
                if res is not None:
                    c_out, (bx0, by0, bx1, by1) = res
                    labels.append((c_out, bx0, by0, bx1, by1))
                    class_counts[c_out] += 1
            if not labels:
                continue

            fn = f"{tag}_d{made}.jpg"
            im.save(os.path.join(DS, "images/defective", fn), quality=92)
            mask.save(os.path.join(DS, "masks", f"{tag}_d{made}.png"))
            with open(os.path.join(DS, "labels", f"{tag}_d{made}.txt"), "w") as lf:
                for cls, a0, b0, a1, b1 in labels:
                    lf.write(f"{cls} {((a0+a1)/2)/W:.6f} {((b0+b1)/2)/H:.6f} {(a1-a0)/W:.6f} {(b1-b0)/H:.6f}\n")
            dts = ";".join(f"{CLASSES_V2[c]}:{int(a0)},{int(b0)},{int(a1)},{int(b1)}" for c, a0, b0, a1, b1 in labels)
            filepath = f"images/defective/{fn}"
            if filepath in existing_files:
                raise SystemExit(f"filename collision: {filepath} already exists -- "
                                  f"re-run with a different --seed or check for a prior partial run")
            new_rows.append({"filepath": filepath, "label": "defective", "defects": dts, "split": "train"})
            made += 1
        print(f"  {board_name}: {made} new images "
              f"(screw-eligible={wants_screw}, coil-eligible={wants_coil})")

    with open(ann_path, "w", newline="") as f:
        fieldnames = ["filepath", "label", "defects", "split"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in existing_rows:
            w.writerow({k: r[k] for k in fieldnames})
        for r in new_rows:
            w.writerow(r)

    with open(os.path.join(DS, "classes.txt"), "w") as f:
        f.write("\n".join(CLASSES_V2) + "\n")

    print(f"\nappended {len(new_rows)} new images to annotations.csv "
          f"(total now {len(existing_rows) + len(new_rows)})")
    print(f"class instance counts added: missing_screw={class_counts[8]}, "
          f"coil_turn_defect={class_counts[9]}")
    print(f"classes.txt rewritten with all {len(CLASSES_V2)} classes")
    print("\nIMPORTANT: run make_kfold_splits.py again now -- annotations.csv changed, "
          "any existing annotations_fold*.csv files are stale.")


if __name__ == "__main__":
    main()
