"""
YOLOv8 implemented directly in PyTorch (no ultralytics) for RF-PCB defect detection.

Architecture follows YOLOv8: CSP/C2f backbone -> PAN-FPN neck -> anchor-free
decoupled detection head with Distribution Focal Loss (DFL). Trains on CUDA.

Classes (PKU PCB-DATASET scheme, matching the reference YOLOv8 model):
  0 missing_hole 1 mouse_bite 2 open_circuit 3 short 4 spur 5 spurious_copper

Assignment uses FCOS-style center-sampling + size-based scale selection (a stable
simplification of YOLOv8's TaskAlignedAssigner); the head, DFL decode, CIoU box loss
and the network itself are YOLOv8.

Usage:
  python yolov8_torch.py --mode train  --epochs 40 --imgsz 512 --batch 8
  python yolov8_torch.py --mode predict --weights runs_rf/best.pt --source RF_Test
"""
import os, csv, math, argparse, random, glob
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (this file lives in src/)
DS = os.path.join(ROOT, "rf_pcb_dataset")


def default_weights():
    """Checkpoint used by the evaluation scripts: $WEIGHTS if set, else your own
    training run (runs_rf/best.pt), else the shipped model restored by
    tools/decompress_model.py (models/best.pt)."""
    if os.environ.get("WEIGHTS"):
        return os.environ["WEIGHTS"]
    for p in (os.path.join(ROOT, "runs_rf", "best.pt"), os.path.join(ROOT, "models", "best.pt")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("No weights found. Run `python tools/decompress_model.py` to restore "
                            "models/best.pt, train with `python src/yolov8_torch.py --mode train`, or set WEIGHTS=...")
_cf = os.path.join(DS, "classes.txt")
CLASSES = open(_cf).read().split() if os.path.exists(_cf) else \
    ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
NC = len(CLASSES); REG_MAX = 16; STRIDES = [8, 16, 32]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLORS = [(255,56,56),(56,255,56),(56,56,255),(255,255,56),(255,56,255),(56,255,255)]


# --------------------------- model blocks ----------------------------------
def autopad(k): return k // 2

class Conv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k), bias=False)
        self.bn = nn.BatchNorm2d(c2); self.act = nn.SiLU(inplace=True)
    def forward(self, x): return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    def __init__(self, c, shortcut=True):
        super().__init__(); self.cv1 = Conv(c, c, 3); self.cv2 = Conv(c, c, 3); self.add = shortcut
    def forward(self, x): return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class C2f(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=True):
        super().__init__(); self.c = c2 // 2
        self.cv1 = Conv(c1, 2*self.c, 1); self.cv2 = Conv((2+n)*self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, shortcut) for _ in range(n))
    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super().__init__(); c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1); self.cv2 = Conv(c_*4, c2, 1)
        self.m = nn.MaxPool2d(k, 1, k // 2)
    def forward(self, x):
        x = self.cv1(x); y1 = self.m(x); y2 = self.m(y1); y3 = self.m(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], 1))


class ResNetBackbone(nn.Module):
    """ImageNet-pretrained ResNet34 -> C3/C4/C5 feature maps (strides 8/16/32).
    ResNet34 shares ResNet18's channel dims (128/256/512) so it's a drop-in upgrade
    with deeper/stronger features (transfer learning)."""
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.layer1 = m.layer1; self.layer2 = m.layer2
        self.layer3 = m.layer3; self.layer4 = m.layer4
        self.out_ch = (128, 256, 512)
        for p in self.stem.parameters(): p.requires_grad_(False)   # freeze low-level
        for p in self.layer1.parameters(): p.requires_grad_(False)
    def forward(self, x):
        x = self.stem(x); x = self.layer1(x)
        c3 = self.layer2(x); c4 = self.layer3(c3); c5 = self.layer4(c4)
        return c3, c4, c5


class YOLOv8(nn.Module):
    """YOLOv8-style detector: pretrained ResNet18 backbone + PAN-FPN neck + DFL head."""
    def __init__(self, nc=NC):
        super().__init__()
        self.nc = nc; self.no = nc + 4 * REG_MAX
        self.backbone = ResNetBackbone()
        c3, c4, c5 = self.backbone.out_ch                      # 128,256,512
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.n1 = C2f(c5 + c4, c4, 1, False)                   # P4 td
        self.n2 = C2f(c4 + c3, c3, 1, False)                   # P3 out
        self.d1 = Conv(c3, c3, 3, 2); self.n3 = C2f(c3 + c4, c4, 1, False)   # P4 out
        self.d2 = Conv(c4, c4, 3, 2); self.n4 = C2f(c4 + c5, c5, 1, False)   # P5 out
        ch = (c3, c4, c5)
        self.head = nn.ModuleList()
        for c in ch:
            cb = max(64, c // 2)
            self.head.append(nn.ModuleDict({
                "reg": nn.Sequential(Conv(c, cb, 3), Conv(cb, cb, 3), nn.Conv2d(cb, 4 * REG_MAX, 1)),
                "cls": nn.Sequential(Conv(c, cb, 3), Conv(cb, cb, 3), nn.Conv2d(cb, nc, 1)),
            }))
        self.register_buffer("dfl_w", torch.arange(REG_MAX, dtype=torch.float32))
        self._init_head()

    def _init_head(self):
        # focal-loss prior: start with low objectness so training is stable
        for h in self.head:
            b = h["cls"][-1].bias.data; b.fill_(-4.6)            # sigmoid(-4.6) ~ 0.01

    def forward(self, x):
        p3, p4, p5 = self.backbone(x)
        t4 = self.n1(torch.cat([self.up(p5), p4], 1))
        o3 = self.n2(torch.cat([self.up(t4), p3], 1))
        o4 = self.n3(torch.cat([self.d1(o3), t4], 1))
        o5 = self.n4(torch.cat([self.d2(o4), p5], 1))
        outs = []
        for f, h in zip((o3, o4, o5), self.head):
            outs.append(torch.cat([h["reg"](f), h["cls"](f)], 1))
        return outs


# --------------------------- decode helpers ---------------------------------
def make_anchors(feats, strides):
    pts, st = [], []
    for f, s in zip(feats, strides):
        _, _, h, w = f.shape
        sx = torch.arange(w, device=f.device) + 0.5
        sy = torch.arange(h, device=f.device) + 0.5
        gy, gx = torch.meshgrid(sy, sx, indexing="ij")
        pts.append(torch.stack((gx, gy), -1).reshape(-1, 2) * s)
        st.append(torch.full((h * w, 1), s, device=f.device))
    return torch.cat(pts), torch.cat(st)

def dfl_decode(reg, dfl_w):           # reg: (B,N,4*REG_MAX) -> (B,N,4) distances in px-stride? (stride units)
    b, n, _ = reg.shape
    reg = reg.view(b, n, 4, REG_MAX).softmax(-1)
    return reg.matmul(dfl_w)

def dist2bbox(dist, anchors):         # dist ltrb (B,N,4) px, anchors (N,2) px
    lt, rb = dist[..., :2], dist[..., 2:]
    x1y1 = anchors - lt; x2y2 = anchors + rb
    return torch.cat([x1y1, x2y2], -1)


# ------------------------------ loss ----------------------------------------
def bbox_ciou(b1, b2, eps=1e-7):
    (x1, y1, x2, y2), (X1, Y1, X2, Y2) = b1.unbind(-1), b2.unbind(-1)
    inter = (torch.min(x2, X2) - torch.max(x1, X1)).clamp(0) * (torch.min(y2, Y2) - torch.max(y1, Y1)).clamp(0)
    w1, h1 = (x2 - x1).clamp(0), (y2 - y1).clamp(0); w2, h2 = (X2 - X1).clamp(0), (Y2 - Y1).clamp(0)
    union = w1 * h1 + w2 * h2 - inter + eps; iou = inter / union
    cw = torch.max(x2, X2) - torch.min(x1, X1); ch = torch.max(y2, Y2) - torch.min(y1, Y1)
    c2 = cw**2 + ch**2 + eps
    rho2 = ((X1 + X2 - x1 - x2)**2 + (Y1 + Y2 - y1 - y2)**2) / 4
    v = (4 / math.pi**2) * (torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps)))**2
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)
    return iou - (rho2 / c2 + alpha * v)

def df_loss(pred, target):            # pred (M,4,REG_MAX) logits, target (M,4) in [0,REG_MAX-1]
    tl = target.long().clamp(0, REG_MAX - 2); tr = tl + 1
    wl = (tr.float() - target); wr = 1 - wl
    p = pred.view(-1, REG_MAX)
    loss = (F.cross_entropy(p, tl.view(-1), reduction="none") * wl.view(-1)
            + F.cross_entropy(p, tr.view(-1), reduction="none") * wr.view(-1))
    return loss.mean()

def focal_bce(logits, target, alpha=0.75, gamma=1.0, class_weights=None):
    """Sigmoid focal loss (per element) — down-weights easy negatives so the rare
    positive anchors actually drive classification learning.

    History: 0.75 (positives weighted 3x negatives) was the ORIGINAL value and
    the only one confirmed to produce real, nonzero, reasonable per-class mAP
    across multiple full 5-fold runs -- it over-fires on some classes (see the
    diagnostic: oxidation_corrosion at up to 18,411 detections/~150 images) but
    it trains. 0.25 (textbook RetinaNet) caused a full collapse (0.000 mAP
    everywhere) when combined with this project's short/early-stopped training
    and the classification head's conservative -4.6 bias init. 0.5 was a
    cautious untested middle ground picked to recover from that collapse
    without re-gambling on either extreme -- but with the SEPARATE
    background-masking bug now confirmed and reverted, fold 0 under alpha=0.5
    still scored far below the historical alpha=0.75 baseline for this exact
    fold (solder_defect 0.001 vs ~0.27, oxidation_corrosion 0.088 vs ~0.30),
    suggesting 0.5 itself -- not just the masking bug -- is underperforming
    for this short-training regime. Reverting to the confirmed-working 0.75 as
    an isolated single-variable test before touching anything else. If
    over-firing precision becomes the dominant problem again once training is
    otherwise healthy, address it via the eval confidence threshold or NMS
    first, since those don't risk destabilizing training the way alpha does.
    
    With per-class weighting: when class_weights is provided, ONLY positive
    samples of rare classes are upweighted to combat class imbalance. Negative
    samples keep standard focal weighting.
    """
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    w = (alpha * target + (1 - alpha) * (1 - target)) * (1 - pt).pow(gamma)
    if class_weights is not None:
        # Multiplicatively upweight positive samples of rare classes:
        # For each positive sample, increase weight by class_weights[c]
        # For negative samples, weight stays the same (only focal modifier applies)
        # This combats class imbalance without amplifying false positives
        pos_weight = target * (class_weights.view(1, 1, -1) - 1.0)  # Add extra weight only for positives
        w = w * (1.0 + pos_weight)  # Multiply: positives get 1.0 + extra, negatives get 1.0
    return ce * w

def build_loss(outs, targets, anchors, strides, dfl_w, class_weights=None):
    """targets: list (per image) of tensor (G,5) = cls,x1,y1,x2,y2 in pixels.
    Vectorised FCOS-style center-sampling assignment + focal cls + CIoU + DFL.
    
    class_weights: (NC,) tensor of weights per class, or None to use uniform weights.
    Applied to aggregate class loss per-class to combat imbalance without destabilizing gradients.
    """
    B = outs[0].shape[0]; device = outs[0].device; N = anchors.shape[0]
    no = NC + 4 * REG_MAX
    pred = torch.cat([o.view(B, no, -1) for o in outs], 2).permute(0, 2, 1)
    pred_reg, pred_cls = pred[..., :4 * REG_MAX], pred[..., 4 * REG_MAX:]
    dist = dfl_decode(pred_reg, dfl_w) * strides.view(1, -1, 1)
    pbox = dist2bbox(dist, anchors)
    ap = anchors; st = strides.squeeze(-1)
    smax = torch.where(st == 8, 64., torch.where(st == 16, 192., 1e9)).to(device)
    smin = torch.where(st == 8, 0., torch.where(st == 16, 48., 160.)).to(device)

    cls_t = torch.zeros((B, N, NC), device=device)
    pos_mask = torch.zeros((B, N), dtype=torch.bool, device=device)
    tgt_box = torch.zeros((B, N, 4), device=device)
    tgt_ltrb = torch.zeros((B, N, 4), device=device)
    axN = ap[:, 0:1]; ayN = ap[:, 1:2]; rad = (2.5 * st).view(-1, 1)
    for bi in range(B):
        g = targets[bi]
        if g.numel() == 0:
            continue
        gcls = g[:, 0].long(); gx1, gy1, gx2, gy2 = g[:, 1], g[:, 2], g[:, 3], g[:, 4]
        gcx = (gx1 + gx2) / 2; gcy = (gy1 + gy2) / 2
        gms = torch.maximum(gx2 - gx1, gy2 - gy1)                  # (G,)
        inside = (axN > gx1) & (axN < gx2) & (ayN > gy1) & (ayN < gy2)      # (N,G)
        center = ((axN - gcx).abs() < rad) & ((ayN - gcy).abs() < rad)
        scale = (gms.view(1, -1) >= smin.view(-1, 1)) & (gms.view(1, -1) <= smax.view(-1, 1))
        cand = inside & center & scale
        area = ((gx2 - gx1) * (gy2 - gy1)).view(1, -1).expand(N, -1).clone()
        nocand = cand.sum(0) == 0
        for gi in torch.where(nocand)[0]:           # rare: GT with no anchor -> nearest P3
            d = (ap[:, 0] - gcx[gi])**2 + (ap[:, 1] - gcy[gi])**2
            d = d + (st != 8).float() * 1e12; ai = int(d.argmin())
            cand[ai, gi] = True
        area[~cand] = 1e12
        pos = cand.any(1)
        assigned = area.argmin(1)                   # (N,) smallest-area GT per anchor
        idx = torch.where(pos)[0]; ga = assigned[idx]
        pos_mask[bi, idx] = True
        cls_t[bi, idx, gcls[ga]] = 1.0
        tgt_box[bi, idx] = torch.stack([gx1[ga], gy1[ga], gx2[ga], gy2[ga]], 1)
        l = (ap[idx, 0] - gx1[ga]) / st[idx]; t = (ap[idx, 1] - gy1[ga]) / st[idx]
        r = (gx2[ga] - ap[idx, 0]) / st[idx]; b = (gy2[ga] - ap[idx, 1]) / st[idx]
        tgt_ltrb[bi, idx] = torch.stack([l, t, r, b], 1).clamp(0, REG_MAX - 1.01)

    npos = int(pos_mask.sum())
    ce_loss = focal_bce(pred_cls, cls_t, class_weights=class_weights)
    cls_loss = ce_loss.sum() / max(npos, 1)
    if npos > 0:
        ciou = bbox_ciou(pbox[pos_mask], tgt_box[pos_mask])
        box_loss = (1 - ciou).mean()
        dfl = df_loss(pred_reg[pos_mask].view(-1, 4, REG_MAX), tgt_ltrb[pos_mask])
    else:
        box_loss = torch.tensor(0., device=device); dfl = torch.tensor(0., device=device)
    return 7.5 * box_loss + 1.0 * cls_loss + 1.5 * dfl, (float(box_loss), float(cls_loss), float(dfl), npos)


# ------------------------------ dataset -------------------------------------
class RFData(Dataset):
    def __init__(self, split, imgsz, augment=False, oversample=1):
        self.imgsz = imgsz; self.augment = augment; self.items = []
        for r in csv.DictReader(open(os.path.join(DS, "annotations.csv"))):
            if r["split"] != split: continue
            self.items.append(r["filepath"])
        if oversample > 1:   # repeat real boards so fine-tuning adapts to real appearance
            real = [p for p in self.items if "real_" in os.path.basename(p)]
            self.items += real * (oversample - 1)
        self.cache = os.path.join(DS, f"cache{imgsz}")
        os.makedirs(self.cache, exist_ok=True)
    def __len__(self): return len(self.items)
    def _img(self, fp):
        cp = os.path.join(self.cache, fp.replace("/", "_").replace("\\", "_"))
        if os.path.exists(cp):
            return Image.open(cp)
        im = Image.open(os.path.join(DS, fp)).convert("RGB").resize((self.imgsz, self.imgsz))
        im.save(cp, quality=90); return im
    def __getitem__(self, i):
        fp = self.items[i]; S = self.imgsz
        im = self._img(fp).convert("RGB")
        boxes = []
        lbl_path = os.path.splitext(os.path.join(DS, fp.replace("images/normal", "labels").replace("images/defective", "labels")))[0] + ".txt"
        if os.path.exists(lbl_path):
            for ln in open(lbl_path):
                c, cx, cy, w, h = map(float, ln.split())
                boxes.append([c, (cx-w/2)*S, (cy-h/2)*S, (cx+w/2)*S, (cy+h/2)*S])
        if self.augment and random.random() < 0.5:               # geometric only: horizontal flip
            # (photometric jitter removed — it erased the brightness cue real solder relies on)
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
            boxes = [[c, S-x2, y1, S-x1, y2] for (c, x1, y1, x2, y2) in boxes]
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
        return x, torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 5))

def collate(batch):
    xs = torch.stack([b[0] for b in batch]); ts = [b[1] for b in batch]; return xs, ts


# ------------------------------ NMS / predict -------------------------------
def nms(boxes, scores, iou_thr=0.45):
    keep = []; idx = scores.argsort(descending=True)
    while idx.numel() > 0:
        i = idx[0]; keep.append(int(i))
        if idx.numel() == 1: break
        xx1 = torch.max(boxes[i, 0], boxes[idx[1:], 0]); yy1 = torch.max(boxes[i, 1], boxes[idx[1:], 1])
        xx2 = torch.min(boxes[i, 2], boxes[idx[1:], 2]); yy2 = torch.min(boxes[i, 3], boxes[idx[1:], 3])
        w = (xx2 - xx1).clamp(0); h = (yy2 - yy1).clamp(0); inter = w * h
        a1 = (boxes[i, 2]-boxes[i, 0])*(boxes[i, 3]-boxes[i, 1])
        a2 = (boxes[idx[1:], 2]-boxes[idx[1:], 0])*(boxes[idx[1:], 3]-boxes[idx[1:], 1])
        iou = inter / (a1 + a2 - inter + 1e-7)
        idx = idx[1:][iou <= iou_thr]
    return keep

@torch.no_grad()
def infer(model, x, conf=0.25, iou=0.45):
    outs = model(x); B = x.shape[0]; no = NC + 4*REG_MAX
    anchors, strides = make_anchors(outs, STRIDES)
    pred = torch.cat([o.view(B, no, -1) for o in outs], 2).permute(0, 2, 1)
    dist = dfl_decode(pred[..., :4*REG_MAX], model.dfl_w) * strides.view(1, -1, 1)
    boxes = dist2bbox(dist, anchors)                          # (B,N,4)
    scores = pred[..., 4*REG_MAX:].sigmoid()                  # (B,N,NC)
    results = []
    for bi in range(B):
        sc, cl = scores[bi].max(1); m = sc > conf
        b, s, c = boxes[bi][m], sc[m], cl[m]
        out = []
        for ci in c.unique():
            mm = c == ci; k = nms(b[mm], s[mm], iou)
            bb = b[mm][k]; ss = s[mm][k]
            for j in range(len(k)):
                out.append((int(ci), float(ss[j]), *[float(v) for v in bb[j]]))
        results.append(out)
    return results


# ------------------------------ train ---------------------------------------
def train(args):
    nw = args.workers
    tr = DataLoader(RFData("train", args.imgsz, augment=(not args.no_aug), oversample=args.oversample), args.batch,
                    shuffle=True, collate_fn=collate, num_workers=nw, persistent_workers=nw > 0, pin_memory=True)
    va = DataLoader(RFData("val", args.imgsz), args.batch, shuffle=False, collate_fn=collate,
                    num_workers=nw, persistent_workers=nw > 0, pin_memory=True)
    model = YOLOv8().to(DEVICE)
    if args.resume and os.path.exists(args.resume):
        model.load_state_dict(torch.load(args.resume, map_location=DEVICE))
        print(f"resumed from {args.resume} (fine-tuning)")
    if args.freeze:                       # freeze backbone -> only neck+head adapt (less overfit)
        for p in model.backbone.parameters(): p.requires_grad_(False)
        print("backbone frozen — training neck + head only")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE == "cuda"))
    os.makedirs("runs_rf", exist_ok=True)
    print(f"train={len(tr.dataset)} val={len(va.dataset)} device={DEVICE} imgsz={args.imgsz} batch={args.batch}")
    best = 1e9
    for ep in range(args.epochs):
        model.train(); agg = [0, 0, 0, 0]; nstep = 0
        for x, ts in tr:
            try:
                x = x.to(DEVICE); ts = [t.to(DEVICE) for t in ts]
                with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
                    outs = model(x); anc, strd = make_anchors(outs, STRIDES)
                    loss, parts = build_loss(outs, ts, anc, strd, model.dfl_w)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                for i in range(3): agg[i] += parts[i]
                agg[3] += parts[3]; nstep += 1
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
        sched.step()
        if DEVICE == "cuda": torch.cuda.empty_cache()
        n = max(nstep, 1)
        # quick val loss
        model.eval(); vl = 0; vmax = 0; nv = 0
        with torch.no_grad():
            for x, ts in va:
                try:
                    x = x.to(DEVICE); ts = [t.to(DEVICE) for t in ts]
                    outs = model(x); anc, strd = make_anchors(outs, STRIDES)
                    l, _ = build_loss(outs, ts, anc, strd, model.dfl_w); vl += float(l); nv += 1
                    pred = torch.cat([o.view(x.shape[0], NC + 4 * REG_MAX, -1) for o in outs], 2).permute(0, 2, 1)
                    vmax = max(vmax, float(pred[..., 4 * REG_MAX:].sigmoid().max()))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); continue
        vl /= max(nv, 1)
        print(f"ep{ep+1}/{args.epochs} box{agg[0]/n:.3f} cls{agg[1]/n:.3f} dfl{agg[2]/n:.3f} "
              f"pos{agg[3]//n} | val_loss {vl:.3f} maxconf {vmax:.3f}", flush=True)
        torch.save(model.state_dict(), "runs_rf/last.pt")
        if vl < best:
            best = vl; torch.save(model.state_dict(), "runs_rf/best.pt")
    print(f"done. best val_loss {best:.3f} -> runs_rf/best.pt")


def predict(args):
    model = YOLOv8().to(DEVICE)
    model.load_state_dict(torch.load(args.weights, map_location=DEVICE)); model.eval()
    out = args.out or "runs_rf/predict"; os.makedirs(out, exist_ok=True)
    paths = sorted([p for p in glob.glob(os.path.join(args.source, "*"))
                    if p.lower().endswith((".jpg", ".jpeg", ".png"))])
    try: font = ImageFont.truetype("arial.ttf", 18)
    except Exception: font = ImageFont.load_default()
    print(f"predicting {len(paths)} images -> {out}/")
    for p in paths:
        im0 = Image.open(p).convert("RGB"); W0, H0 = im0.size
        x = torch.from_numpy(np.array(im0.resize((args.imgsz, args.imgsz)))).permute(2,0,1).float().div(255).unsqueeze(0).to(DEVICE)
        dets = infer(model, x, args.conf, 0.45)[0]
        sx, sy = W0 / args.imgsz, H0 / args.imgsz
        d = ImageDraw.Draw(im0)
        for ci, sc, x1, y1, x2, y2 in dets:
            bb = [x1*sx, y1*sy, x2*sx, y2*sy]; col = COLORS[ci % len(COLORS)]
            d.rectangle(bb, outline=col, width=3)
            lab = f"{CLASSES[ci]} {sc:.2f}"
            d.rectangle([bb[0], bb[1]-18, bb[0]+len(lab)*9, bb[1]], fill=col)
            d.text((bb[0]+2, bb[1]-17), lab, fill=(0,0,0), font=font)
        im0.save(os.path.join(out, os.path.basename(p)))
        print(f"  {os.path.basename(p)}: {len(dets)} detections")
    print(f"done -> {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "predict"], required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weights", default="runs_rf/best.pt")
    ap.add_argument("--source", default="rf_pcb_dataset/images/defective")
    ap.add_argument("--out", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", default="", help="weights to fine-tune from")
    ap.add_argument("--oversample", type=int, default=1, help="repeat factor for real boards")
    ap.add_argument("--freeze", action="store_true", help="freeze backbone (fine-tune head only)")
    ap.add_argument("--no-aug", dest="no_aug", action="store_true", help="disable train-time augmentation")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    train(args) if args.mode == "train" else predict(args)
