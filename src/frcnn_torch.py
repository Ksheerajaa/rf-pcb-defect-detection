"""
Faster R-CNN (torchvision, COCO-pretrained) fine-tuned for RF-PCB defect detection.
Pure torch + CUDA, no ultralytics. Stronger + more data-efficient than the hand-rolled
YOLOv8 for our small dataset (pretrained FPN detection head transfers well).

7 classes (torchvision labels are 1-indexed; 0 = background):
  1 missing_hole 2 mouse_bite 3 open_circuit 4 short 5 spur 6 spurious_copper 7 solder_defect

Usage:
  python frcnn_torch.py --mode train  --epochs 12 --imgsz 512 --batch 2
  python frcnn_torch.py --mode eval
"""
import os, csv, glob, json, argparse, random, numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (this file lives in src/)
DS = os.path.join(ROOT, "rf_pcb_dataset")
CLASSES = open(os.path.join(DS, "classes.txt")).read().split(); NC = len(CLASSES)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HOLDOUT = {"RF4", "RF7", "RF8", "RF11"}


def get_model(imgsz):
    m = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT",
                                          min_size=imgsz, max_size=imgsz,
                                          box_detections_per_img=100)
    inf = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(inf, NC + 1)   # +1 background
    return m


class DetData(Dataset):
    def __init__(self, split, imgsz):
        self.imgsz = imgsz; self.items = []
        for r in csv.DictReader(open(os.path.join(DS, "annotations.csv"))):
            if r["split"] == split:
                self.items.append(r["filepath"])
        self.cache = os.path.join(DS, f"cache{imgsz}"); os.makedirs(self.cache, exist_ok=True)
    def __len__(self): return len(self.items)
    def _img(self, fp):
        cp = os.path.join(self.cache, fp.replace("/", "_").replace("\\", "_"))
        if os.path.exists(cp): return Image.open(cp).convert("RGB")
        im = Image.open(os.path.join(DS, fp)).convert("RGB").resize((self.imgsz, self.imgsz))
        im.save(cp, quality=90); return im
    def __getitem__(self, i):
        fp = self.items[i]; S = self.imgsz
        im = self._img(fp); x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
        lp = os.path.splitext(os.path.join(DS, fp).replace("images/normal", "labels").replace("images/defective", "labels"))[0] + ".txt"
        boxes, labs = [], []
        if os.path.exists(lp):
            for ln in open(lp):
                c, cx, cy, w, h = map(float, ln.split())
                x1, y1, x2, y2 = (cx-w/2)*S, (cy-h/2)*S, (cx+w/2)*S, (cy+h/2)*S
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2]); labs.append(int(c) + 1)
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        target = {"boxes": boxes, "labels": torch.tensor(labs, dtype=torch.int64)}
        return x, target

def collate(b): return list(zip(*b))


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2-ix1)*max(0, iy2-iy1); ua = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua > 0 else 0


def train(args):
    tr = DataLoader(DetData("train", args.imgsz), args.batch, shuffle=True, collate_fn=collate, num_workers=0)
    model = get_model(args.imgsz).to(DEVICE)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=args.lr, momentum=0.9, weight_decay=5e-4)
    # linear warmup (first epoch) then cosine — prevents early divergence
    warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.05, total_iters=len(tr))
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(args.epochs - 1, 1))
    os.makedirs("runs_frcnn", exist_ok=True)
    print(f"train={len(tr.dataset)} device={DEVICE} imgsz={args.imgsz} batch={args.batch} classes={NC} lr={args.lr}")
    best_loss = 1e9
    for ep in range(args.epochs):
        model.train(); tot = 0; n = 0
        for imgs, tgts in tr:
            try:
                imgs = [i.to(DEVICE) for i in imgs]; tgts = [{k: v.to(DEVICE) for k, v in t.items()} for t in tgts]
                ld = model(imgs, tgts); loss = sum(ld.values())            # no AMP (stability)
                if not torch.isfinite(loss):                               # skip bad batch
                    opt.zero_grad(set_to_none=True); continue
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # grad clipping
                opt.step()
                if ep == 0: warm.step()
                tot += float(loss); n += 1
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
        if ep > 0: cos.step()
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
        el = tot/max(n, 1)
        print(f"ep{ep+1}/{args.epochs} loss {el:.3f}", flush=True)
        torch.save(model.state_dict(), "runs_frcnn/last.pt")
        if el < best_loss:                       # keep the best-by-loss checkpoint
            best_loss = el; torch.save(model.state_dict(), "runs_frcnn/best.pt")
    print(f"done -> runs_frcnn/best.pt (best loss {best_loss:.3f})")


@torch.no_grad()
def _infer(model, im, imgsz, conf):
    x = torch.from_numpy(np.array(im.resize((imgsz, imgsz)))).permute(2, 0, 1).float().div(255).to(DEVICE)
    o = model([x])[0]
    out = []
    for b, l, s in zip(o["boxes"].cpu().numpy(), o["labels"].cpu().numpy(), o["scores"].cpu().numpy()):
        if s >= conf: out.append((int(l)-1, float(s), b.tolist()))
    return out


def ap_class(preds, gts, ngt, thr):
    P = sorted(preds, key=lambda z: -z[1]); matched = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    tp = np.zeros(len(P)); fp = np.zeros(len(P))
    for i, (fp_, sc, box) in enumerate(P):
        best, bj = thr, -1
        for j, g in enumerate(gts.get(fp_, [])):
            v = iou(box, g)
            if v >= best and not matched[fp_][j]: best, bj = v, j
        if bj >= 0: tp[i] = 1; matched[fp_][bj] = True
        else: fp[i] = 1
    if ngt == 0: return 0.0
    tpc, fpc = np.cumsum(tp), np.cumsum(fp); rec = tpc/ngt; prec = tpc/np.maximum(tpc+fpc, 1e-9)
    return sum((prec[rec >= t].max() if np.any(rec >= t) else 0) for t in np.linspace(0, 1, 101))/101


def eval_syn(model, imgsz):
    val = [r["filepath"] for r in csv.DictReader(open(os.path.join(DS, "annotations.csv"))) if r["split"] == "val"]
    preds = {c: [] for c in range(NC)}; gts = {c: {} for c in range(NC)}; ngt = {c: 0 for c in range(NC)}
    for fp in val:
        im = Image.open(os.path.join(DS, fp)).convert("RGB"); S = imgsz
        lp = os.path.splitext(os.path.join(DS, fp).replace("images/normal", "labels").replace("images/defective", "labels"))[0]+".txt"
        gb = {c: [] for c in range(NC)}
        if os.path.exists(lp):
            for ln in open(lp):
                c, cx, cy, w, h = map(float, ln.split()); c = int(c)
                gb[c].append([(cx-w/2)*S, (cy-h/2)*S, (cx+w/2)*S, (cy+h/2)*S])
        for c in range(NC): gts[c][fp] = np.zeros(len(gb[c]), bool); ngt[c] += len(gb[c]); gts[c][fp+"__b"] = gb[c]
        for ci, sc, b in _infer(model, im, imgsz, 0.05): preds[ci].append((fp, sc, b))
    # remap gts to per-file box lists for ap_class
    print("\n" + "="*70)
    print("  FASTER R-CNN (torchvision, COCO-pretrained) — SYNTHETIC VAL")
    print("="*70)
    print(f"{'Class':<18}{'GT':>7}{'mAP@50':>10}{'mAP@50-95':>12}")
    print("-"*70)
    ious = np.arange(0.5, 1.0, 0.05); m50s = []; m5095s = []
    for c in range(NC):
        g = {fp: gts[c][fp+"__b"] for fp in val}
        ap50 = ap_class(preds[c], g, ngt[c], 0.5)
        ap5095 = np.mean([ap_class(preds[c], g, ngt[c], t) for t in ious])
        m50s.append(ap50); m5095s.append(ap5095)
        print(f"{CLASSES[c]:<18}{ngt[c]:>7}{ap50:>10.3f}{ap5095:>12.3f}")
    print("-"*70)
    print(f"{'all':<18}{sum(ngt.values()):>7}{np.mean(m50s):>10.3f}{np.mean(m5095s):>12.3f}")
    print("="*70)


def eval_real(model, imgsz):
    labels = json.load(open("outputs/rf_real_labels.json")); SOL = CLASSES.index("solder_defect")
    det = {}
    for f in sorted(glob.glob("RF_Test/*.jpeg")):
        name = os.path.splitext(os.path.basename(f))[0]; im = Image.open(f).convert("RGB"); W, H = im.size
        sx, sy = W/imgsz, H/imgsz
        det[name] = [(sc, [b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy]) for (ci, sc, b) in _infer(model, im, imgsz, 0.05) if ci == SOL]
    def ev(names, conf):
        TP = FP = FN = 0
        for name in names:
            im = Image.open(f"RF_Test/{name}.jpeg"); W, H = im.size
            gts = [[x1*W, y1*H, x2*W, y2*H] for (x1, y1, x2, y2) in labels[name]]
            preds = [b for (sc, b) in det[name] if sc >= conf]; matched = [False]*len(gts)
            for pb in preds:
                cx, cy = (pb[0]+pb[2])/2, (pb[1]+pb[3])/2; hit = -1
                for j, g in enumerate(gts):
                    if not matched[j] and g[0] <= cx <= g[2] and g[1] <= cy <= g[3]: hit = j; break
                if hit >= 0: matched[hit] = True; TP += 1
                else: FP += 1
            FN += matched.count(False)
        P = TP/(TP+FP) if TP+FP else 0; R = TP/(TP+FN) if TP+FN else 0; F1 = 2*P*R/(P+R) if P+R else 0
        return P, R, F1, TP, FP, FN
    print("\n=== REAL held-out boards (RF4,7,8,11) — solder_defect ===")
    print(f"{'conf':>6}{'P':>8}{'R':>8}{'F1':>8}{'TP':>5}{'FP':>5}{'FN':>5}")
    for c in [0.10, 0.20, 0.30, 0.40, 0.50]:
        P, R, F1, TP, FP, FN = ev(sorted(HOLDOUT), c); print(f"{c:>6.2f}{P:>8.3f}{R:>8.3f}{F1:>8.3f}{TP:>5}{FP:>5}{FN:>5}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval"], required=True)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2); ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--weights", default="runs_frcnn/best.pt")
    a = ap.parse_args(); random.seed(0); torch.manual_seed(0)
    if a.mode == "train": train(a)
    else:
        m = get_model(a.imgsz).to(DEVICE); m.load_state_dict(torch.load(a.weights, map_location=DEVICE)); m.eval()
        eval_syn(m, a.imgsz); eval_real(m, a.imgsz)


if __name__ == "__main__":
    main()
