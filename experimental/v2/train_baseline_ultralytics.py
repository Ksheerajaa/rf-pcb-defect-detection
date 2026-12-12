"""
Phase 4.3 — standard ultralytics YOLOv8n baseline, trained on the identical v2
dataset/fold split as train_rf_v2.py. Comparison-only: this does NOT replace the
primary custom-torch pipeline (yolov8_torch.py / train_rf_v2.py) -- it exists so
the paper's results table has a recognizable, standard reference number next to
the custom model's numbers, which reviewers expect.

`ultralytics` is NOT added to requirements.txt (keeps the core pipeline
dependency-light, per the project's stated "no ultralytics" design decision for
the primary model) -- install it separately just for this comparison:
  pip install ultralytics

ultralytics expects a specific on-disk layout (images/train, images/val,
labels/train, labels/val + a data.yaml) that doesn't match how rf_pcb_dataset_v2/
is organized (flat images/{normal,defective}/ + labels/, split driven by the CSV).
This script materializes that layout for one fold under
rf_pcb_dataset_v2_ultra/fold{k}/ using symlinks (falls back to copying if the
OS/filesystem doesn't allow symlinks, e.g. Windows without Developer Mode /
admin rights) -- it does not duplicate rf_pcb_dataset_v2/ itself.

Usage:
  pip install ultralytics
  python train_baseline_ultralytics.py --fold 0 --epochs 60 --imgsz 512 --batch 8
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, csv, shutil, argparse

ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset_v2")
CLASSES = open(os.path.join(DS, "classes.txt")).read().split()


def _link_or_copy(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)


def materialize_fold(fold, out_root):
    """Build the ultralytics-expected directory tree for one fold. Images without
    a label file (normal/background boards) get an EMPTY .txt written alongside
    them -- ultralytics accepts an empty label file as an explicit "no objects"
    image; relying on a missing file for this varies across ultralytics versions,
    so we write it explicitly for compatibility."""
    ann_csv = os.path.join(DS, f"annotations_fold{fold}.csv")
    if not os.path.exists(ann_csv):
        raise SystemExit(f"{ann_csv} not found -- run make_kfold_splits.py --k <K> first")

    for split in ("train", "val"):
        os.makedirs(os.path.join(out_root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_root, "labels", split), exist_ok=True)

    n = {"train": 0, "val": 0}
    for r in csv.DictReader(open(ann_csv)):
        split = r["split"]
        if split not in ("train", "val"):
            continue
        fp = r["filepath"]
        base = os.path.splitext(os.path.basename(fp))[0]
        img_dst = os.path.join(out_root, "images", split, os.path.basename(fp))
        _link_or_copy(os.path.join(DS, fp), img_dst)

        lbl_src_rel = fp.replace("images/normal", "labels").replace("images/defective", "labels")
        lbl_src = os.path.splitext(os.path.join(DS, lbl_src_rel))[0] + ".txt"
        lbl_dst = os.path.join(out_root, "labels", split, base + ".txt")
        if os.path.exists(lbl_src):
            _link_or_copy(lbl_src, lbl_dst)
        else:
            open(lbl_dst, "w").close()   # explicit empty label = background image
        n[split] += 1

    yaml_path = os.path.join(out_root, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(out_root)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"nc: {len(CLASSES)}\n")
        f.write("names:\n")
        for i, c in enumerate(CLASSES):
            f.write(f"  {i}: {c}\n")
    print(f"materialized fold {fold}: train={n['train']} val={n['val']} -> {out_root}")
    return yaml_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--model", default="yolov8n.pt", help="starting weights (COCO-pretrained)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0,
                     help="DataLoader workers. DEFAULT 0 -- ultralytics defaults to 8, which "
                     "hits the same Windows WinError 1455 (paging file too small, CUDA DLL "
                     "reload per spawned worker) that train_rf_v2.py hit at its old default of "
                     "4. Only raise this if you've enlarged your Windows page file.")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics not installed -- run: pip install ultralytics")

    out_root = os.path.join(ROOT, "rf_pcb_dataset_v2_ultra", f"fold{args.fold}")
    yaml_path = materialize_fold(args.fold, out_root)

    run_name = f"rf_v2_ultra_fold{args.fold}"
    model = YOLO(args.model)
    model.train(
        data=yaml_path, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        seed=args.seed, project=os.path.join(ROOT, "runs_rf_v2_ultra"), name=run_name,
        exist_ok=True, patience=max(20, args.epochs // 3), workers=args.workers,
    )
    print(f"done -- weights under runs_rf_v2_ultra/{run_name}/weights/best.pt")
    print("run model.val(data=yaml_path) yourself, or reuse this script's YOLO(...) "
          "object, for the metrics eval_kfold.py's comparison table expects.")


if __name__ == "__main__":
    main()
