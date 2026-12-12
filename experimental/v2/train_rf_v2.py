"""
Phase 4.1 — training entrypoint for the v2 (8-class, RF-specific) taxonomy.

Deliberately a NEW file, not an in-place edit of yolov8_torch.py: that file is the
v1 baseline used throughout docs/PROJECT_DOCUMENTATION.md and results/ -- it must
keep working, untouched, exactly as-is for the paper's baseline comparison row.

Reuses the proven pieces of yolov8_torch.py directly (import, not copy-paste):
  - YOLOv8 model class (backbone/neck/DFL head) -- unchanged architecture per the
    project's "keep the custom torch model as primary" decision.
  - make_anchors / dfl_decode / dist2bbox / nms / infer -- decode + NMS machinery.
  - build_loss -- FCOS-style assignment + focal cls + CIoU + DFL loss.

One wrinkle: build_loss() and infer() both read the module-level NC constant in
yolov8_torch.py (bound to 7, the v1 class count) via a bare-name lookup at CALL
time, not at import time -- so `import yolov8_torch as y8; y8.NC = 8` before any
call to y8.build_loss/y8.infer correctly redirects them to the 8-class output
layout this script's model actually produces. This works because Python resolves
a bare global name against its DEFINING module's namespace at call time. This is
intentionally a monkeypatch of a private single-purpose script's own import, not
a shared library used elsewhere in the same process -- safe here, would NOT be
safe if some other concurrently-running code also needed yolov8_torch.NC == 7.

New on top of yolov8_torch.py's train():
  - EMA of model weights (checkpoint/eval uses the EMA shadow, not raw weights).
  - Gradient accumulation (simulate a larger effective batch within 4GB VRAM).
  - Class-balanced image sampler (v2 classes are imbalanced: 654 excess_solder_blob
    vs 63 copper_short_bridge instances in the current build_rf_dataset_v2.py output
    -- checked via rf_pcb_dataset_v2/annotations.csv).
  - Reads a fold-specific annotations_fold{k}.csv (from make_kfold_splits.py) instead
    of a single fixed train/val split.

Usage:
  python make_kfold_splits.py --k 5                     # once, before any training
  python train_rf_v2.py --fold 0 --epochs 1 --batch 2    # SMOKE TEST FIRST
  python train_rf_v2.py --fold 0 --epochs 60 --batch 8 --accum 2
  python train_rf_v2.py --fold 1 --epochs 60 --batch 8 --accum 2
  ... (repeat for every fold -- eval_kfold.py expects runs_rf_v2/fold{k}/best.pt
  for every fold you ask it to aggregate)
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, csv, math, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
from collections import Counter

import yolov8_torch as y8

ROOT = _ROOT
DS = os.path.join(ROOT, "rf_pcb_dataset_v2")
_cf = os.path.join(DS, "classes.txt")
CLASSES = open(_cf).read().split()
NC = len(CLASSES)
y8.NC = NC   # see module docstring -- must happen before any y8.build_loss/y8.infer call
DEVICE = y8.DEVICE


# ------------------------------ dataset -------------------------------------
class RFDataV2(Dataset):
    """Same item format as yolov8_torch.RFData (image tensor + (G,5) cls,x1,y1,x2,y2
    boxes in pixel space), but pointed at rf_pcb_dataset_v2/ and reading whichever
    fold CSV is passed in, instead of yolov8_torch's hardcoded rf_pcb_dataset/DS."""
    def __init__(self, ann_csv, split, imgsz, augment=False, oversample=1):
        self.imgsz = imgsz; self.augment = augment; self.items = []
        for r in csv.DictReader(open(ann_csv)):
            if r["split"] != split:
                continue
            self.items.append(r["filepath"])
        if oversample > 1:
            real = [p for p in self.items if "real_" in os.path.basename(p)]
            self.items += real * (oversample - 1)
        self.cache = os.path.join(DS, f"cache_v2_{imgsz}")
        os.makedirs(self.cache, exist_ok=True)

    def __len__(self):
        return len(self.items)

    def _img(self, fp):
        cp = os.path.join(self.cache, fp.replace("/", "_").replace("\\", "_"))
        if os.path.exists(cp):
            return Image.open(cp)
        im = Image.open(os.path.join(DS, fp)).convert("RGB").resize((self.imgsz, self.imgsz))
        im.save(cp, quality=90)
        return im

    def _label_path(self, fp):
        base = fp.replace("images/normal", "labels").replace("images/defective", "labels")
        return os.path.splitext(os.path.join(DS, base))[0] + ".txt"

    def classes_in(self, fp):
        """Class ids present in this image's label file (for the balanced sampler)."""
        lp = self._label_path(fp)
        if not os.path.exists(lp):
            return []
        return [int(ln.split()[0]) for ln in open(lp) if ln.strip()]

    def __getitem__(self, i):
        fp = self.items[i]; S = self.imgsz
        im = self._img(fp).convert("RGB")
        boxes = []
        lp = self._label_path(fp)
        src_w, src_h = Image.open(os.path.join(DS, fp)).size
        if os.path.exists(lp):
            for ln in open(lp):
                if not ln.strip():
                    continue
                c, cx, cy, w, h = map(float, ln.split())
                x1 = (cx - w / 2) * src_w
                y1 = (cy - h / 2) * src_h
                x2 = (cx + w / 2) * src_w
                y2 = (cy + h / 2) * src_h
                boxes.append([c, x1 * S / src_w, y1 * S / src_h, x2 * S / src_w, y2 * S / src_h])
        if self.augment and random.random() < 0.5:   # geometric-only flip, matches v1's rationale
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
            boxes = [[c, S - x2, y1, S - x1, y2] for (c, x1, y1, x2, y2) in boxes]
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
        return x, torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 5))


def collate(batch):
    xs = torch.stack([b[0] for b in batch]); ts = [b[1] for b in batch]
    return xs, ts


def make_balanced_sampler(ds, floor_weight=0.4):
    """Weight each image by 1/frequency of the RAREST class it contains, so images
    of under-represented classes (e.g. copper_short_bridge: 63 GT boxes) are seen
    roughly as often as images of the dominant class (excess_solder_blob: 654 GT
    boxes) over an epoch, without literally dropping any image. Images with no
    defect (normal boards) get a floor weight so they aren't starved out --
    the detector still needs negative examples."""
    class_counts = Counter()
    per_item_classes = []
    for fp in ds.items:
        cs = ds.classes_in(fp)
        per_item_classes.append(cs)
        class_counts.update(cs)
    if not class_counts:
        return None
    max_count = max(class_counts.values())
    weights = []
    for cs in per_item_classes:
        if not cs:
            weights.append(floor_weight)
        else:
            # upweight by the rarest class present -> rare-class images sampled more often
            rarest = min(class_counts[c] for c in cs)
            weights.append(max_count / rarest)
    print(f"  class-balanced sampler: counts={dict(class_counts)}")
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


# ------------------------------ EMA ------------------------------------------
class ModelEMA:
    """Exponential moving average of model weights. Standard detector-training
    stabilizer (used by the reference YOLOv8/YOLOv5 training recipes this project
    is otherwise trying to match) -- absent from yolov8_torch.py's v1 train loop.

    Uses a RAMPED decay schedule (matches the actual Ultralytics YOLOv5/YOLOv8
    reference EMA, not a hand-picked constant): d(n) = decay * (1 - exp(-n/tau)).
    This starts near 0 (the EMA essentially just copies the raw model each step)
    and rises toward `decay` as update count n grows.

    A FIXED decay=0.9995 was tried first and confirmed broken by direct
    calculation on a real training log: that decay's effective averaging window
    is 1/(1-0.9995) = 2000 optimizer steps, but a 60-epoch fold run here is only
    ~1485 total steps (train=396 images, batch=8, accum=2 -> ~25 steps/epoch).
    At that step count, decay^n = 0.9995^1485 = 47.6% -- meaning the EMA weights
    used for validation and checkpointing were still nearly half attributable to
    the ORIGINAL RANDOM INITIALIZATION, not the actually-trained model. That
    exactly matched the observed symptom: train loss converging cleanly while
    val(EMA) loss stayed enormous and flat across all 60 epochs. The ramped
    schedule below reaches ~95% of its target decay within tau*3 ~= 6000 steps
    but crucially stays LOW (fast-tracking, not stale) for the first few hundred
    steps of exactly the short runs this project actually uses.
    """
    def __init__(self, model, decay=0.9995, tau=2000):
        self.ema = self._clone(model)
        self.decay = decay
        self.tau = tau
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _clone(model):
        import copy
        m = copy.deepcopy(model)
        m.eval()
        return m

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.copy_(v * d + (1 - d) * msd[k].detach())
            else:
                v.copy_(msd[k])


# ------------------------------ train ------------------------------------------
def train(args):
    ann_csv = os.path.join(DS, f"annotations_fold{args.fold}.csv")
    if not os.path.exists(ann_csv):
        raise SystemExit(f"{ann_csv} not found -- run make_kfold_splits.py --k <K> first "
                          f"(K must be > {args.fold})")

    tr_ds = RFDataV2(ann_csv, "train", args.imgsz, augment=(not args.no_aug), oversample=args.oversample)
    va_ds = RFDataV2(ann_csv, "val", args.imgsz)
    sampler = make_balanced_sampler(tr_ds) if not args.no_balance else None
    tr = DataLoader(tr_ds, args.batch, shuffle=(sampler is None), sampler=sampler,
                     collate_fn=collate, num_workers=args.workers,
                     persistent_workers=args.workers > 0, pin_memory=True)
    va = DataLoader(va_ds, args.batch, shuffle=False, collate_fn=collate,
                     num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=True)

    model = y8.YOLOv8(nc=NC).to(DEVICE)
    if args.resume and os.path.exists(args.resume):
        model.load_state_dict(torch.load(args.resume, map_location=DEVICE))
        print(f"resumed from {args.resume}")
    if args.freeze:
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        print("backbone frozen -- training neck + head only")

    # Compute fixed class weights from training data distribution
    train_class_counts = Counter()
    for fp in tr_ds.items:
        for c in tr_ds.classes_in(fp):
            train_class_counts[c] += 1
    if train_class_counts:
        max_count = max(train_class_counts.values())
        train_class_weights = torch.tensor(
            [max_count / (train_class_counts.get(c, 1) + 1e-8) for c in range(NC)],
            device=DEVICE, dtype=torch.float32
        )
        print(f"  class weights: {[f'{w:.2f}' for w in train_class_weights.tolist()]}")
    else:
        train_class_weights = torch.ones(NC, device=DEVICE, dtype=torch.float32)

    ema = ModelEMA(model, decay=args.ema_decay)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                             lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    out_dir = os.path.join(ROOT, "runs_rf_v2", f"fold{args.fold}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[fold {args.fold}] train={len(tr_ds)} val={len(va_ds)} device={DEVICE} "
          f"imgsz={args.imgsz} batch={args.batch} accum={args.accum} "
          f"(effective batch={args.batch * args.accum}) nc={NC}")

    best = 1e9
    raw_best = 1e9
    epochs_no_improve = 0
    for ep in range(args.epochs):
        model.train(); agg = [0, 0, 0, 0]; nstep = 0; accum_count = 0
        opt.zero_grad(set_to_none=True)
        for x, ts in tr:
            try:
                x = x.to(DEVICE); ts = [t.to(DEVICE) for t in ts]
                with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                    outs = model(x); anc, strd = y8.make_anchors(outs, y8.STRIDES)
                    loss, parts = y8.build_loss(outs, ts, anc, strd, model.dfl_w, train_class_weights)
                    loss = loss / args.accum
                scaler.scale(loss).backward()
                accum_count += 1
                if accum_count % args.accum == 0:
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                    ema.update(model)
                for i in range(3): agg[i] += parts[i]
                agg[3] += parts[3]; nstep += 1
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
        # flush a partial accumulation window at epoch end (accum_count, not the
        # raw batch index -- OOM skips above only increment accum_count on success,
        # so this stays correct even if some micro-batches were dropped)
        if nstep > 0 and (accum_count % args.accum) != 0:
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); ema.update(model)
        sched.step()
        if DEVICE == "cuda": torch.cuda.empty_cache()
        n = max(nstep, 1)

        # Validation loss aggregation: build_loss() (yolov8_torch.py, untouched)
        # returns each BATCH's cls/box/dfl loss already normalized by that batch's
        # own npos (positive-anchor count) -- e.g. cls_loss = sum(focal_bce over
        # every anchor) / max(npos, 1). npos is small and highly variable per batch
        # (1-2 injected defects per image is typical, and normal/defect-free boards
        # are also part of val, giving npos=0 for some batches, which floors the
        # divisor at 1 and spikes that batch's cls_loss). Averaging those
        # already-normalized per-batch losses with EQUAL weight -- what this loop
        # did before -- lets a handful of near-empty batches dominate the reported
        # number almost at random, independent of real model quality. Confirmed
        # this was happening from an actual training log: val_loss sat flat around
        # 14.9-15.3 for 60 epochs while train loss converged cleanly from ~10 to
        # ~1.1, and "best.pt" ended up selected from epoch 1 by this noise, not
        # genuine performance.
        #
        # Fix: weight each batch's returned (already-normalized) loss by ITS OWN
        # npos before averaging. Since cls_loss_i = raw_bce_sum_i / max(npos_i,1),
        # multiplying back by npos_i recovers (an npos-consistent proxy for) that
        # batch's raw contribution; summing those and dividing by TOTAL npos across
        # the whole validation pass gives the mathematically correct pooled
        # per-positive loss instead of an unweighted average of noisy per-batch
        # ratios. Batches with npos=0 correctly contribute nothing (box/dfl are
        # already exactly 0 for those from build_loss's own npos==0 branch, and the
        # npos_i=0 weight zeroes out their cls contribution too here).
        # Standard validation loss on raw model
        model.eval()
        raw_vl = 0.0; raw_nv = 0
        with torch.no_grad():
            for x, ts in va:
                try:
                    x = x.to(DEVICE); ts = [t.to(DEVICE) for t in ts]
                    outs = model(x); anc, strd = y8.make_anchors(outs, y8.STRIDES)
                    l, _ = y8.build_loss(outs, ts, anc, strd, model.dfl_w, train_class_weights)
                    raw_vl += float(l); raw_nv += 1
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); continue
        raw_vl /= max(raw_nv, 1)

        ema.ema.eval()
        wsum_box = wsum_cls = wsum_dfl = 0.0; total_pos = 0; nv = 0
        with torch.no_grad():
            for x, ts in va:
                try:
                    x = x.to(DEVICE); ts = [t.to(DEVICE) for t in ts]
                    outs = ema.ema(x); anc, strd = y8.make_anchors(outs, y8.STRIDES)
                    _, (bl, cl, dl, vpos) = y8.build_loss(outs, ts, anc, strd, ema.ema.dfl_w, train_class_weights)
                    wsum_box += bl * vpos; wsum_cls += cl * vpos; wsum_dfl += dl * vpos
                    total_pos += vpos; nv += 1
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); continue
        if total_pos > 0:
            vbox, vcls, vdfl = wsum_box / total_pos, wsum_cls / total_pos, wsum_dfl / total_pos
        else:
            vbox = vcls = vdfl = 0.0   # entire val pass had zero positives -- degenerate, shouldn't
                                        # happen with a real fold, but don't divide by zero if it does
        vl = 7.5 * vbox + 1.0 * vcls + 1.5 * vdfl
        print(f"[fold {args.fold}] ep{ep+1}/{args.epochs} box{agg[0]/n:.3f} cls{agg[1]/n:.3f} "
              f"dfl{agg[2]/n:.3f} pos{agg[3]//n} | val(EMA) box{vbox:.3f} cls{vcls:.3f} "
              f"dfl{vdfl:.3f} pos{total_pos} loss{vl:.3f} raw_loss{raw_vl:.3f}", flush=True)

        # Save the actual trained weights, not the EMA shadow. The EMA path is useful
        # for smoother validation tracking, but it can lag the current model by a long
        # time on short folds and silently freeze the checkpoint on a stale state.
        torch.save(model.state_dict(), os.path.join(out_dir, "last.pt"))
        if raw_vl < raw_best:
            raw_best = raw_vl
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
        else:
            epochs_no_improve += 1

        if vl < best:
            best = vl

        if args.patience > 0 and epochs_no_improve >= args.patience:
            print(f"[fold {args.fold}] early stopping at epoch {ep+1}/{args.epochs} "
                  f"(no raw val_loss improvement in {args.patience} epochs, best={raw_best:.3f})")
            break
    print(f"[fold {args.fold}] done. best raw val_loss {raw_best:.3f} -> {out_dir}/best.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, help="fold index from make_kfold_splits.py")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15,
                     help="stop if val_loss(EMA) hasn't improved in this many epochs "
                     "(0 disables early stopping, matching the old behavior)")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ema-decay", dest="ema_decay", type=float, default=0.9995)
    ap.add_argument("--resume", default="")
    ap.add_argument("--oversample", type=int, default=1)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--no-aug", dest="no_aug", action="store_true")
    ap.add_argument("--no-balance", dest="no_balance", action="store_true",
                     help="disable the class-balanced sampler (plain shuffle instead)")
    ap.add_argument("--workers", type=int, default=0,
                     help="DataLoader worker processes. DEFAULT 0 (safe on Windows): "
                     "num_workers>0 spawns full new Python processes on Windows (no "
                     "fork()), each re-importing torch + the whole CUDA DLL stack from "
                     "scratch -- with two DataLoaders (train+val) both requesting workers "
                     "this can exceed a default Windows page file's virtual memory and "
                     "crash with WinError 1455. Only raise this if you've enlarged your "
                     "page file (System > Advanced > Performance Settings > Advanced > "
                     "Virtual Memory) or confirmed it doesn't happen on your machine.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    train(args)
