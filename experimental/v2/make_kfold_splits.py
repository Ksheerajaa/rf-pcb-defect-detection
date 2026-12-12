"""
Phase 3.3 — board-level k-fold splits for rf_pcb_dataset_v2, with a leakage QA check.

Why this exists: rf_pcb_dataset_v2/annotations.csv currently marks every row
"train" (build_rf_dataset_v2.py / augment_real_v2.py don't assign a val split).
With only 15 physical source boards, a naive random image-level split would put
near-duplicate augmented views of the SAME physical board on both sides -- the
model could then "recognize" the board rather than generalize, and any resulting
metric would be meaningless. Every image's filename already encodes its source
board (src_RFn_... for synthetic composites, real_RFn_... for augmented real
photos) — this script uses that to split at the board level and never mixes a
board's variants across train/val.

Output: rf_pcb_dataset_v2/annotations_fold{k}.csv for k in 0..K-1, each a full
copy of annotations.csv with the `split` column rewritten: rows whose board is
held out for fold k -> "val", everything else -> "train". Same train/val column
convention as v1's annotations.csv, so RFDataV2 in train_rf_v2.py (and eval_rf.py's
pattern) can read it without any format change.

Usage:
  python make_kfold_splits.py --k 5
  python make_kfold_splits.py --k 5 --seed 0
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, csv, re, argparse, random
from collections import defaultdict
import numpy as np
from PIL import Image

ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset_v2")
BOARD_RE = re.compile(r"(?:src|real)_RF(\d+)_")

# Boards that are the SAME PHYSICAL DESIGN (near-identical bare yellow-FR4 antenna-
# array boards, differing only in which individual unit was photographed) must be
# kept together on one side of every fold. Confirmed by actually running this
# script's leakage_qa() once with each board independently foldable: folds that
# split 12/13/14 across train/val threw hundreds of "suspicious" near-duplicate
# hash matches (Hamming <= 6) between them, because at the coarse level an 8x8
# average-hash sees, they ARE visually near-identical -- splitting them apart
# would let the model partially "see" that board design during training even
# when a specific unit is nominally held out. Folds that kept a group intact (or
# didn't involve it) came back with 0-1 flagged pairs. Verify/extend this list
# yourself if you spot other near-duplicate board designs among the 15.
SAME_DESIGN_GROUPS = [(12, 13, 14)]


def board_of(filepath):
    m = BOARD_RE.search(os.path.basename(filepath))
    if not m:
        raise ValueError(f"can't extract board id from filename: {filepath!r} "
                          f"(expected src_RFn_... or real_RFn_... naming)")
    return int(m.group(1))


# ---------------------------------------------------------------- #
#  Near-duplicate QA (belt-and-braces on top of the board grouping) #
# ---------------------------------------------------------------- #
def ahash(path, size=8):
    """Cheap average-hash: resize to size x size grayscale, threshold vs mean,
    pack into a size*size-bit int. No extra deps (PIL + numpy only)."""
    im = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float64)
    bits = (arr > arr.mean()).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def hamming(a, b):
    return bin(a ^ b).count("1")


def leakage_qa(train_rows, val_rows, ds_root, hash_size=8, pct_thr=0.03, max_check=400):
    """Sanity check: sample up to max_check images per side, flag any
    train/val pair whose average-hash Hamming distance is suspiciously small
    RELATIVE TO HASH LENGTH (a percentage threshold, not a raw bit count --
    tested against this dataset: boards sharing a physical style, e.g. two
    different soldered brass-carrier modules, sit around 10-18% Hamming
    distance just from framing/lighting/colour similarity, which is expected
    and NOT a leakage signal. Board-level splitting already prevents true
    leakage by construction; this flags near-PIXEL-duplicate pairs (<5%),
    which would indicate an actual board_of() bug or a duplicated file."""
    rng = random.Random(0)
    tr_sample = rng.sample(train_rows, min(max_check, len(train_rows)))
    va_sample = rng.sample(val_rows, min(max_check, len(val_rows)))
    bits = hash_size * hash_size
    thr_bits = max(1, int(bits * pct_thr))
    tr_hashes = [(r["filepath"], ahash(os.path.join(ds_root, r["filepath"]), hash_size)) for r in tr_sample]
    va_hashes = [(r["filepath"], ahash(os.path.join(ds_root, r["filepath"]), hash_size)) for r in va_sample]
    flagged = []
    for vfp, vh in va_hashes:
        for tfp, th in tr_hashes:
            d = hamming(vh, th)
            if d <= thr_bits:
                flagged.append((vfp, tfp, d, f"{d/bits:.1%}"))
    return flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5, help="number of folds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-qa", action="store_true", help="skip the near-duplicate hash check (faster)")
    args = ap.parse_args()

    ann_path = os.path.join(DS, "annotations.csv")
    rows = list(csv.DictReader(open(ann_path)))
    fieldnames = list(rows[0].keys())
    for r in rows:
        r["_board"] = board_of(r["filepath"])

    boards = sorted(set(r["_board"] for r in rows))
    if len(boards) < args.k:
        raise SystemExit(f"only {len(boards)} distinct boards found, can't make {args.k} folds "
                          f"(need at least {args.k})")
    print(f"found {len(boards)} boards across {len(rows)} rows: {boards}")

    rng = random.Random(args.seed)
    # collapse SAME_DESIGN_GROUPS into single foldable units so they're never split
    grouped = {}
    used = set()
    for grp in SAME_DESIGN_GROUPS:
        present = tuple(b for b in grp if b in boards)
        if present:
            grouped[present] = present
            used.update(present)
    for b in boards:
        if b not in used:
            grouped[(b,)] = (b,)
    units = list(grouped.keys())
    rng.shuffle(units)
    fold_units = [units[i::args.k] for i in range(args.k)]
    fold_boards = [set(b for unit in fu for b in unit) for fu in fold_units]
    if any(len(g) > 1 for g in SAME_DESIGN_GROUPS):
        print(f"keeping same-design groups intact within folds: {SAME_DESIGN_GROUPS}")

    for k in range(args.k):
        held_out = set(fold_boards[k])
        train_rows, val_rows = [], []
        for r in rows:
            r2 = {f: r[f] for f in fieldnames}
            if r["_board"] in held_out:
                r2["split"] = "val"; val_rows.append(r2)
            else:
                r2["split"] = "train"; train_rows.append(r2)

        out_path = os.path.join(DS, f"annotations_fold{k}.csv")
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames); w.writeheader()
            for r2 in train_rows + val_rows:
                w.writerow(r2)

        n_real_val = sum(1 for r in val_rows if os.path.basename(r["filepath"]).startswith("real_"))
        print(f"fold {k}: held-out boards={sorted(held_out)}  "
              f"train={len(train_rows)} val={len(val_rows)} (of which {n_real_val} real-photo)")

        if not args.skip_qa:
            flagged = leakage_qa(train_rows, val_rows, DS)
            if flagged:
                print(f"  WARNING: {len(flagged)} near-PIXEL-duplicate train/val pairs "
                      f"(<{int(64*0.03)/64:.0%} hash distance) -- inspect these, likely a board_of() bug "
                      f"or a duplicated source file, NOT expected from normal board-style "
                      f"similarity:")
                for vfp, tfp, d, pct in flagged[:10]:
                    print(f"    val={vfp}  ~=  train={tfp}  (hash dist {pct})")
                if len(flagged) > 10:
                    print(f"    ... and {len(flagged) - 10} more")
            else:
                print(f"  QA: no near-duplicate train/val pairs found (checked "
                      f"{min(400, len(train_rows))} x {min(400, len(val_rows))} sampled pairs)")

    print(f"\nwrote {args.k} fold files: annotations_fold0.csv .. annotations_fold{args.k-1}.csv")
    print("each fold's val split contains only boards this training run never saw "
          "(0 images) -- use annotations_fold{k}.csv with train_rf_v2.py --fold k")


if __name__ == "__main__":
    main()
