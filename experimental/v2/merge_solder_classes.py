"""
One-time migration: relabels the EXISTING rf_pcb_dataset_v2/ dataset (built
before defect_render_v2.py's solder classes were merged) from the old 10-class
scheme to the new 6-class merged scheme. Run this ONCE after pulling the
updated defect_render_v2.py -- it does not regenerate any images, only rewrites
labels/*.txt, annotations.csv, and classes.txt to match.

Old (10): excess_solder_blob, solder_bridge, solder_splatter, insufficient_solder,
          cold_solder_joint, oxidation_corrosion, trace_crack_open,
          copper_short_bridge, missing_screw, coil_turn_defect
New (6):  solder_defect (merges the first 5), oxidation_corrosion,
          trace_crack_open, copper_short_bridge, missing_screw, coil_turn_defect

Nothing about the images themselves changes -- only which integer class id and
which name string each existing box is tagged with. An image that happened to
have, say, both an excess_solder_blob box AND a solder_bridge box simply ends
up with two solder_defect boxes -- perfectly valid, no special handling needed.

Safe to re-run: detects if classes.txt is already the new 6-class list and
exits without changes if so, instead of double-migrating.

IMPORTANT: run make_kfold_splits.py again after this -- label content changed
even though row count/filenames didn't, so any existing annotations_fold*.csv
files are stale (they'd still reference the old 10-class ids and would badly
mismatch a model now being trained with nc=6).

Usage:
  python merge_solder_classes.py
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, csv

from defect_render_v2 import STYLES, CLASSES_V2, STYLE_TO_CLASS

ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset_v2")

OLD_NAME_TO_NEW_NAME = {STYLES[i]: CLASSES_V2[STYLE_TO_CLASS[i]] for i in range(len(STYLES))}
OLD_ID_TO_NEW_ID = STYLE_TO_CLASS   # old label .txt files use the OLD 10-class integer ids


def main():
    classes_path = os.path.join(DS, "classes.txt")
    current = open(classes_path).read().split()
    if current == CLASSES_V2:
        print("classes.txt already matches the new 6-class scheme -- nothing to do.")
        return
    if len(current) != len(STYLES) or current != STYLES:
        raise SystemExit(f"classes.txt doesn't match the expected OLD 10-class list either "
                          f"(found {current}) -- refusing to guess a mapping. Check manually.")

    # 1) relabel every label .txt file
    labels_dir = os.path.join(DS, "labels")
    n_files = n_lines = 0
    for fn in os.listdir(labels_dir):
        if not fn.endswith(".txt"):
            continue
        path = os.path.join(labels_dir, fn)
        lines = [ln for ln in open(path) if ln.strip()]
        if not lines:
            continue
        new_lines = []
        for ln in lines:
            parts = ln.split()
            old_id = int(parts[0])
            new_id = OLD_ID_TO_NEW_ID[old_id]
            new_lines.append(f"{new_id} {' '.join(parts[1:])}\n")
            n_lines += 1
        open(path, "w").writelines(new_lines)
        n_files += 1
    print(f"relabelled {n_lines} boxes across {n_files} label files")

    # 2) relabel annotations.csv's `defects` column (uses NAME strings, not ids)
    ann_path = os.path.join(DS, "annotations.csv")
    rows = list(csv.DictReader(open(ann_path)))
    n_defects = 0
    for r in rows:
        if not r["defects"]:
            continue
        parts = []
        for part in r["defects"].split(";"):
            name, coords = part.split(":")
            new_name = OLD_NAME_TO_NEW_NAME.get(name, name)   # already-new names pass through unchanged
            parts.append(f"{new_name}:{coords}")
            n_defects += 1
        r["defects"] = ";".join(parts)
    with open(ann_path, "w", newline="") as f:
        fieldnames = ["filepath", "label", "defects", "split"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})
    print(f"relabelled {n_defects} defect entries across {len(rows)} annotations.csv rows")

    # 3) rewrite classes.txt to the new 6-class list
    with open(classes_path, "w") as f:
        f.write("\n".join(CLASSES_V2) + "\n")
    print(f"classes.txt rewritten: {CLASSES_V2}")

    # sanity summary
    from collections import Counter
    dc = Counter()
    for r in rows:
        if r["defects"]:
            for part in r["defects"].split(";"):
                dc[part.split(":")[0]] += 1
    print("\nfinal per-class instance counts after merge:")
    for k, v in sorted(dc.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")

    print("\nIMPORTANT: run make_kfold_splits.py again now -- label content changed, "
          "any existing annotations_fold*.csv files are stale and reference the old "
          "10-class ids.")


if __name__ == "__main__":
    main()
