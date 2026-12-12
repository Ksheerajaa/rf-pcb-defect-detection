"""
Phase 5 — aggregate evaluation across all k folds trained by train_rf_v2.py:
mean +/- std per-class and overall Precision/Recall/mAP@50/mAP@50-95, PLUS
bootstrap resampling confidence intervals on the pooled real-photo predictions.

This directly answers docs/PROJECT_DOCUMENTATION.md's "Finding #0" (real F1
swinging 0.32-0.58 across identical reruns at n=11 boxes) by reporting the
actual spread instead of a single point estimate -- keep that transparency,
it's a strength of this project's existing reporting, don't regress it here.

Two numbers are reported per metric, kept separate on purpose (same discipline
the project already applies elsewhere between synthetic and real results):
  - "held-out (all)"       : every val-split image for that fold (synthetic
                              composites + real-photo augmentations of the
                              held-out boards) -- larger n, lower variance,
                              but partly synthetic.
  - "held-out (real-only)" : ONLY filenames starting with real_ -- smaller n,
                              higher variance, but these are actual photographs
                              of physical boards the model never trained on.
                              This is the paper-relevant number.

The AP/IoU machinery below mirrors eval_rf.py's ap_at()/iou() pattern (same
logic, parametrized per-fold instead of hardcoded to runs_rf/annotations.csv)
rather than importing eval_rf.py directly, since that script executes model
loading and evaluation as top-level side effects at import time and is written
for the single fixed v1 split, not a fold loop.

Usage:
  python eval_kfold.py --k 5                     # after training all 5 folds
  python eval_kfold.py --k 5 --folds 0 2 4        # subset, if some folds aren't
                                                     trained yet
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, csv, argparse, random
import numpy as np
from PIL import Image

import yolov8_torch as y8

ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset_v2")
CLASSES = open(os.path.join(DS, "classes.txt")).read().split()
NC = len(CLASSES)
# NOTE: this MUST match whatever --imgsz the fold's best.pt was actually trained
# with (train_rf_v2.py's own default is 512, not 384 -- this constant used to be
# hardcoded to 384 and silently evaluated every fold at the wrong resolution,
# which disproportionately hurt the smallest-box classes: an 11px trace_crack_open
# box shrinks to ~4px at 384 vs ~6px at the trained 512, likely below what the
# model's stride-8 feature grid can localize). Set from --imgsz in main(); only
# used as a fallback if this module's functions are called directly without going
# through main() first.
IMGSZ = 512
IOUS = np.arange(0.5, 1.0, 0.05)


# ------------------------------------------------------------------ #
#  Pure-numpy AP/IoU machinery (no torch) -- unit-testable in isolation #
# ------------------------------------------------------------------ #
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def ap_at(preds_c, gts_c, ngt_c, thr):
    """preds_c: list of (image_id, score, box). gts_c: dict image_id -> list of
    boxes. ngt_c: total GT box count for this class. Returns (ap, precision_arr,
    recall_arr) -- same COCO-style 101-point interpolation as eval_rf.py."""
    P = sorted(preds_c, key=lambda z: -z[1])
    matched = {k: np.zeros(len(v), bool) for k, v in gts_c.items()}
    tp = np.zeros(len(P)); fp = np.zeros(len(P))
    for i, (img_id, sc, box) in enumerate(P):
        gb = gts_c.get(img_id, []); best, bj = thr, -1
        for j, gg in enumerate(gb):
            v = iou(box, gg)
            if v >= best and not matched[img_id][j]:
                best, bj = v, j
        if bj >= 0:
            tp[i] = 1; matched[img_id][bj] = True
        else:
            fp[i] = 1
    if ngt_c == 0:
        return 0.0, np.array([]), np.array([])
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    rec = tpc / ngt_c; prec = tpc / np.maximum(tpc + fpc, 1e-9)
    ap = sum((prec[rec >= t].max() if np.any(rec >= t) else 0) for t in np.linspace(0, 1, 101)) / 101
    return ap, prec, rec


def pr_at_conf(preds_c, gts_c, ngt_c, conf_thr=0.25, iou_thr=0.5):
    mm = {k: np.zeros(len(v), bool) for k, v in gts_c.items()}
    tp = fp = 0
    sel = sorted([z for z in preds_c if z[1] >= conf_thr], key=lambda z: -z[1])
    for img_id, sc, box in sel:
        gb = gts_c.get(img_id, []); best, bj = iou_thr, -1
        for j, gg in enumerate(gb):
            v = iou(box, gg)
            if v >= best and not mm[img_id][j]:
                best, bj = v, j
        if bj >= 0:
            tp += 1; mm[img_id][bj] = True
        else:
            fp += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / ngt_c if ngt_c else 0.0
    return prec, rec


def bootstrap_ci(preds, gts, ngt, n_boot=1000, seed=0, alpha=0.05):
    """Bootstrap resample IMAGES (the sampling unit, not individual boxes -- boxes
    within an image aren't independent) with replacement, recompute class-agnostic
    mAP@50 each resample, return (point_estimate, lo, hi) at the given alpha."""
    rng = np.random.RandomState(seed)
    image_ids = sorted(gts.keys())
    if len(image_ids) < 3:
        point, _, _ = ap_at(preds, gts, ngt, 0.5)
        return point, point, point
    boots = []
    for _ in range(n_boot):
        sample_ids = rng.choice(image_ids, size=len(image_ids), replace=True)
        # de-duplicate sampled ids into a synthetic id space so repeats don't
        # collide in the `matched` dict inside ap_at()
        id_map = {}
        for i, iid in enumerate(sample_ids):
            id_map.setdefault(iid, []).append(i)
        boot_gts = {}
        boot_preds = []
        for iid, copies in id_map.items():
            for copy_i in copies:
                new_id = (iid, copy_i)
                boot_gts[new_id] = gts.get(iid, [])
        preds_by_img = {}
        for (img_id, sc, box) in preds:
            preds_by_img.setdefault(img_id, []).append((sc, box))
        for iid, copies in id_map.items():
            for copy_i in copies:
                new_id = (iid, copy_i)
                for sc, box in preds_by_img.get(iid, []):
                    boot_preds.append((new_id, sc, box))
        boot_ngt = sum(len(v) for v in boot_gts.values())
        ap, _, _ = ap_at(boot_preds, boot_gts, boot_ngt, 0.5)
        boots.append(ap)
    boots = np.array(boots)
    point, _, _ = ap_at(preds, gts, ngt, 0.5)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, lo, hi


# ------------------------------------------------------------------ #
#  Model-dependent evaluation (needs torch + trained weights)         #
# ------------------------------------------------------------------ #
def load_gt(fp, real_only_filter=None, imgsz=None):
    if imgsz is None:
        imgsz = IMGSZ
    lp = os.path.splitext(os.path.join(DS, fp).replace("images/normal", "labels")
                           .replace("images/defective", "labels"))[0] + ".txt"
    g = []
    if os.path.exists(lp):
        src_w, src_h = Image.open(os.path.join(DS, fp)).size
        for ln in open(lp):
            if not ln.strip():
                continue
            c, cx, cy, w, h = map(float, ln.split())
            x1 = (cx - w / 2) * src_w
            y1 = (cy - h / 2) * src_h
            x2 = (cx + w / 2) * src_w
            y2 = (cy + h / 2) * src_h
            g.append([int(c), x1 * imgsz / src_w, y1 * imgsz / src_h,
                      x2 * imgsz / src_w, y2 * imgsz / src_h])
    return g


def evaluate_fold(fold, weights_path, real_only, imgsz=None):
    import torch
    from PIL import Image

    if imgsz is None:
        imgsz = IMGSZ

    y8.NC = NC
    model = y8.YOLOv8(nc=NC).to(y8.DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=y8.DEVICE))
    model.eval()

    ann_csv = os.path.join(DS, f"annotations_fold{fold}.csv")
    val = [r["filepath"] for r in csv.DictReader(open(ann_csv)) if r["split"] == "val"]
    if real_only:
        val = [fp for fp in val if os.path.basename(fp).startswith("real_")]
    if not val:
        return None

    preds = {c: [] for c in range(NC)}
    gts = {c: {} for c in range(NC)}
    ngt = {c: 0 for c in range(NC)}
    for fp in val:
        im = Image.open(os.path.join(DS, fp)).convert("RGB").resize((imgsz, imgsz))
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(y8.DEVICE)
        with torch.no_grad():
            dets = y8.infer(model, x, conf=0.05, iou=0.45)[0]
        g = load_gt(fp, imgsz=imgsz)
        for c in range(NC):
            gboxes = [gg[1:] for gg in g if gg[0] == c]
            gts[c][fp] = gboxes; ngt[c] += len(gboxes)
        for ci, sc, x1, y1, x2, y2 in dets:
            preds[ci].append((fp, sc, [x1, y1, x2, y2]))

    per_class = {}
    for c in range(NC):
        ap50, _, _ = ap_at(preds[c], gts[c], ngt[c], 0.5)
        ap5095 = np.mean([ap_at(preds[c], gts[c], ngt[c], t)[0] for t in IOUS])
        pr, rc = pr_at_conf(preds[c], gts[c], ngt[c])
        per_class[CLASSES[c]] = dict(gt=ngt[c], precision=pr, recall=rc, map50=ap50, map5095=ap5095)

    all_preds = [(fp, sc, box) for c in range(NC) for (fp, sc, box) in preds[c]]
    all_gts = {fp: [gg[1:] for gg in load_gt(fp, imgsz=imgsz)] for fp in val}
    all_ngt = sum(len(v) for v in all_gts.values())
    point, lo, hi = bootstrap_ci(all_preds, all_gts, all_ngt, n_boot=500)

    return dict(fold=fold, n_images=len(val), per_class=per_class,
                overall=dict(
                    precision=np.mean([v["precision"] for v in per_class.values()]),
                    recall=np.mean([v["recall"] for v in per_class.values()]),
                    map50=np.mean([v["map50"] for v in per_class.values()]),
                    map5095=np.mean([v["map5095"] for v in per_class.values()]),
                ),
                class_agnostic_map50=dict(point=point, lo=lo, hi=hi),
                raw=(all_preds, all_gts, all_ngt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--folds", type=int, nargs="*", default=None,
                     help="evaluate only these fold indices (default: all 0..k-1)")
    ap.add_argument("--imgsz", type=int, default=512,
                     help="MUST match the --imgsz used to train the fold's best.pt "
                     "(train_rf_v2.py's own default is 512). This used to be hardcoded "
                     "to 384 here, silently evaluating every fold at the wrong "
                     "resolution -- see defect_render_v2.py-related discussion.")
    args = ap.parse_args()
    global IMGSZ
    IMGSZ = args.imgsz
    fold_ids = args.folds if args.folds is not None else list(range(args.k))

    results_all, results_real = [], []
    pooled_real_preds, pooled_real_gts, pooled_real_ngt = [], {}, 0
    for k in fold_ids:
        wpath = os.path.join(ROOT, "runs_rf_v2", f"fold{k}", "best.pt")
        if not os.path.exists(wpath):
            print(f"[skip] fold {k}: {wpath} not found (train it first with train_rf_v2.py --fold {k})")
            continue
        print(f"\nevaluating fold {k} ({wpath})...")
        r_all = evaluate_fold(k, wpath, real_only=False, imgsz=args.imgsz)
        r_real = evaluate_fold(k, wpath, real_only=True, imgsz=args.imgsz)
        if r_all: results_all.append(r_all)
        if r_real:
            results_real.append(r_real)
            ap_, gt_, ngt_ = r_real["raw"]
            offset = len(pooled_real_gts)
            for fp, sc, box in ap_:
                pooled_real_preds.append((f"f{k}_{fp}", sc, box))
            for fp, boxes in gt_.items():
                pooled_real_gts[f"f{k}_{fp}"] = boxes
            pooled_real_ngt += ngt_

    if not results_all:
        raise SystemExit("no trained folds found -- run train_rf_v2.py --fold <k> for at least one fold first")

    def agg(results, label):
        print(f"\n{'='*78}\n  {label}  ({len(results)} fold(s))\n{'='*78}")
        for c in CLASSES:
            m50 = [r["per_class"][c]["map50"] for r in results]
            print(f"  {c:<22} mAP@50 = {np.mean(m50):.3f} +/- {np.std(m50):.3f}  "
                  f"(n_folds={len(m50)}, per-fold={['%.2f'%v for v in m50]})")
        m50o = [r["overall"]["map50"] for r in results]
        m5095o = [r["overall"]["map5095"] for r in results]
        pr = [r["overall"]["precision"] for r in results]
        rc = [r["overall"]["recall"] for r in results]
        print(f"  {'OVERALL':<22} precision = {np.mean(pr):.3f} +/- {np.std(pr):.3f}")
        print(f"  {'':<22} recall    = {np.mean(rc):.3f} +/- {np.std(rc):.3f}")
        print(f"  {'':<22} mAP@50    = {np.mean(m50o):.3f} +/- {np.std(m50o):.3f}")
        print(f"  {'':<22} mAP@50-95 = {np.mean(m5095o):.3f} +/- {np.std(m5095o):.3f}")

    agg(results_all, "HELD-OUT (ALL: synthetic + real-photo augmentations)")
    if results_real:
        agg(results_real, "HELD-OUT (REAL-ONLY -- paper-relevant number)")

    if pooled_real_gts:
        print(f"\n{'='*78}\n  POOLED REAL-PHOTO BOOTSTRAP 95% CI (all real images, each scored by "
              f"the model that never trained on its board)\n{'='*78}")
        point, lo, hi = bootstrap_ci(pooled_real_preds, pooled_real_gts, pooled_real_ngt, n_boot=1000)
        print(f"  class-agnostic mAP@50 = {point:.3f}  (95% CI [{lo:.3f}, {hi:.3f}], "
              f"n_images={len(pooled_real_gts)}, n_gt_boxes={pooled_real_ngt})")
        print(f"\n  This is the headline real-world number for the paper -- report it as")
        print(f"  \"{point:.3f} (95% CI {lo:.3f}-{hi:.3f}, n={len(pooled_real_gts)} real images "
              f"pooled across {len(results_real)} held-out folds)\", not as a bare point estimate.")

    with open(os.path.join(ROOT, "results_v2", "kfold_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold", "subset", "class", "gt", "precision", "recall", "map50", "map5095"])
        for results, subset in ((results_all, "all"), (results_real, "real_only")):
            for r in results:
                for c, m in r["per_class"].items():
                    w.writerow([r["fold"], subset, c, m["gt"], f"{m['precision']:.3f}",
                                f"{m['recall']:.3f}", f"{m['map50']:.3f}", f"{m['map5095']:.3f}"])
    print(f"\nsaved results_v2/kfold_metrics.csv")


if __name__ == "__main__":
    main()
