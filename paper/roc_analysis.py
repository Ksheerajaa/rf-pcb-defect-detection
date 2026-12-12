"""Compute ROC/AUC from saved scores (no inference). Inputs: outputs/scores.npy, y_true.npy (MIIC),
outputs/roc_raw.json (from roc_dump.py), outputs/rf_real_labels.json. Writes roc_results.json + fig_roc.png.

usage: python paper/roc_analysis.py --out-dir results/roc      (from the repository root)"""
import os, json, argparse, numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--base-dir", default=".", help="project root containing outputs/ (default: current dir)")
ap.add_argument("--out-dir", default="results/roc", help="where to write roc_results.json and fig_roc.png")
ap.add_argument("--holdout", nargs="+", default=["RF4", "RF7", "RF8", "RF11"], help="held-out real boards")
args = ap.parse_args()
B = args.base_dir; OUT = args.out_dir; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
def boot(y, s, n=2000):
    y, s = np.asarray(y), np.asarray(s); a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        a.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
R = {}
# ---- (a) MIIC image-level
s = np.load(f"{B}/outputs/scores.npy"); y = np.load(f"{B}/outputs/y_true.npy")
R["miic"] = {"auc": float(roc_auc_score(y, s)), "ci": boot(y, s), "n_pos": int(y.sum()), "n_neg": int((1-y).sum())}
curves = {"miic": roc_curve(y, s)[:2]}
raw = json.load(open(f"{B}/outputs/roc_raw.json")); C = raw["classes"]; NC = len(C)
# ---- (b) synthetic validation, image level
ys, ss = [], []; pc = {c: ([], []) for c in range(NC)}
for fp, d in raw["synthetic_val"].items():
    det = d["det384"]; gtc = {int(g[0]) for g in d["gt"]}
    ys.append(1 if d["label"] == "defective" else 0); ss.append(max([x[1] for x in det], default=0.0))
    for c in range(NC):
        pc[c][0].append(1 if c in gtc else 0); pc[c][1].append(max([x[1] for x in det if x[0] == c], default=0.0))
R["synthetic_image"] = {"auc": float(roc_auc_score(ys, ss)), "ci": boot(ys, ss), "n_pos": int(sum(ys)), "n_neg": len(ys)-int(sum(ys))}
curves["synthetic_image"] = roc_curve(ys, ss)[:2]
R["synthetic_per_class"] = {}
for c in range(NC):
    yy, sc = pc[c]
    R["synthetic_per_class"][C[c]] = {"auc": float(roc_auc_score(yy, sc)), "n_pos": int(sum(yy))}
    curves["cls_" + C[c]] = roc_curve(yy, sc)[:2]
R["synthetic_macro_auc"] = float(np.mean([v["auc"] for v in R["synthetic_per_class"].values()]))
# ---- (c) real held-out boards: region-level ROC from box-derived solder score maps
lab = json.load(open(f"{B}/outputs/rf_real_labels.json")); SOL = C.index("solder_defect")
HOLD = args.holdout; G = 64
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix*iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter; return inter/u if u > 0 else 0
def nms(d, t=0.5):
    d = sorted(d, key=lambda z: -z[0]); k = []
    for sc, b in d:
        if all(iou(b, kb) < t for _, kb in k): k.append((sc, b))
    return k
MODES = {"Single view (384 px)": ["det384"], "Multi-scale TTA (384+512 px)": ["det384", "det512"],
         "TTA + horizontal flip": ["det384", "det512", "det384_flip", "det512_flip"]}
def dets(name, keys):
    return nms([(x[1], x[2:]) for k in keys for x in raw["real"][name][k] if x[0] == SOL])
cc = (np.arange(G) + 0.5) / G; X, Y = np.meshgrid(cc, cc)
def maps(name, keys):
    sm = np.zeros((G, G)); gm = np.zeros((G, G), bool)
    for sc, b in dets(name, keys):
        m = (X >= b[0]) & (X <= b[2]) & (Y >= b[1]) & (Y <= b[3]); sm[m] = np.maximum(sm[m], sc)
    for b in lab[name]:
        gm |= (X >= b[0]) & (X <= b[2]) & (Y >= b[1]) & (Y <= b[3])
    return sm.ravel(), gm.ravel()
def f1_at(names, keys, conf):
    TP = FP = FN = 0
    for n in names:
        gts = lab[n]; mt = [False]*len(gts)
        for sc, pb in dets(n, keys):
            if sc < conf: continue
            cx, cy = (pb[0]+pb[2])/2, (pb[1]+pb[3])/2; hit = -1
            for j, g in enumerate(gts):
                if not mt[j] and g[0] <= cx <= g[2] and g[1] <= cy <= g[3]: hit = j; break
            if hit >= 0: mt[hit] = True; TP += 1
            else: FP += 1
        FN += mt.count(False)
    P = TP/(TP+FP) if TP+FP else 0; Rr = TP/(TP+FN) if TP+FN else 0
    return dict(P=P, R=Rr, F1=2*P*Rr/(P+Rr) if P+Rr else 0, TP=TP, FP=FP, FN=FN, conf=conf)
R["real_region"] = {}
for mode, keys in MODES.items():
    S, Yg, per = [], [], {}
    for n in HOLD:
        s_, g_ = maps(n, keys); S.append(s_); Yg.append(g_)
        if g_.any(): per[n] = float(roc_auc_score(g_, s_))
    S = np.concatenate(S); Yg = np.concatenate(Yg)
    ops = [f1_at(HOLD, keys, c) for c in np.round(np.arange(0.10, 0.55, 0.05), 2)]
    R["real_region"][mode] = {"auc": float(roc_auc_score(Yg, S)), "per_board": per, "n_pos_cells": int(Yg.sum()), "n_cells": int(len(Yg)),
                              "best_f1_op": max(ops, key=lambda z: z["F1"]), "ops": ops}
    curves["real_" + mode] = roc_curve(Yg, S)[:2]
# Wilson CI for recall 8/11 style values
def wilson(k, n, z=1.96):
    p = k/n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d; return [float(c-h), float(c+h)]
R["wilson"] = {f"{k}/11": wilson(k, 11) for k in range(1, 12)}
json.dump(R, open(f"{OUT}/roc_results.json", "w"), indent=1)
# ---- figure
fig, ax = plt.subplots(1, 3, figsize=(13.8, 4.6), dpi=300)
def base(a, t):
    a.plot([0, 1], [0, 1], ls="--", c="#999999", lw=1); a.set_xlim(0, 1); a.set_ylim(0, 1.01)
    a.set_xlabel("False positive rate", fontsize=11); a.set_ylabel("True positive rate", fontsize=11); a.set_title(t, fontsize=11.5); a.grid(alpha=0.3)
f, t = curves["miic"]; ax[0].plot(f, t, lw=2.2, c="#1f77b4", label=f"PatchCore, AUC = {R['miic']['auc']:.4f}")
base(ax[0], "(a) MIIC test set, image level"); ax[0].legend(loc="lower right", fontsize=9.5)
f, t = curves["synthetic_image"]; ax[1].plot(f, t, lw=2.6, c="k", label=f"Defective vs normal, AUC = {R['synthetic_image']['auc']:.3f}")
cols = plt.cm.tab10(np.arange(NC))
for c in range(NC):
    f, t = curves["cls_" + C[c]]; ax[1].plot(f, t, lw=1.2, c=cols[c], label=f"{C[c].replace('_', ' ')}, AUC = {R['synthetic_per_class'][C[c]]['auc']:.3f}")
base(ax[1], "(b) Synthetic RF validation, image level"); ax[1].legend(loc="lower right", fontsize=7.6)
for (mode, cl) in zip(MODES, ["#2ca02c", "#d62728", "#9467bd"]):
    f, t = curves["real_" + mode]; ax[2].plot(f, t, lw=2, c=cl, label=f"{mode}, AUC = {R['real_region'][mode]['auc']:.3f}")
base(ax[2], "(c) Held-out real RF boards, solder region level"); ax[2].legend(loc="lower right", fontsize=8.6)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_roc.png", bbox_inches="tight", pad_inches=0.04)
print(json.dumps({k: v for k, v in R.items() if k != "wilson"}, indent=1)[:6000])
