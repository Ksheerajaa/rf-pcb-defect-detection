"""
Performance graphs for the MIIC anomaly-detection model, generated from the saved
image-level scores (outputs/scores.npy, outputs/y_true.npy).

Note: the MIIC model is a single-pass memory-bank method (frozen backbone, no epochs),
so it has no training/loss curves. The appropriate performance graphs for an anomaly
detector are produced instead: ROC, precision-recall, score distribution, a metric-
vs-threshold sweep, the input-resolution ablation, and a normalized confusion matrix.
"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, confusion_matrix

s = np.load("outputs/scores.npy")
y = np.load("outputs/y_true.npy")

# operating point: Max-F1
fpr, tpr, thr = roc_curve(y, s)
roc_auc = auc(fpr, tpr)
prec, rec, pr_thr = precision_recall_curve(y, s)
ap = average_precision_score(y, s)

# threshold sweep for precision/recall/F1
ts = np.linspace(s.min(), s.max(), 200)
P, R, F = [], [], []
for t in ts:
    yp = (s >= t).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum()); fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    P.append(p); R.append(r); F.append(f)
P, R, F = map(np.array, (P, R, F))
best_t = ts[int(np.argmax(F))]

ACC = "#1f4e79"; BLUE = "#2e75b6"; ORANGE = "#ed7d31"; GREEN = "#548235"

# ============ Figure 1: normalized confusion matrix (parallels Fig 5.1/5.2) ============
yp = (s >= best_t).astype(int)
cm = confusion_matrix(y, yp)                 # rows = true, cols = predicted (sklearn)
cmn = cm / cm.sum(axis=1, keepdims=True)     # normalize per true class (recall)
M = cmn.T                                    # -> rows = predicted, cols = true (ultralytics conv.)
fig, ax = plt.subplots(figsize=(5.2, 4.6))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["normal", "defect"]); ax.set_yticklabels(["normal", "defect"])
ax.set_xlabel("True"); ax.set_ylabel("Predicted")
ax.set_title("MIIC model - Normalized Confusion Matrix", fontsize=11)
for i in range(2):       # i = predicted (row), j = true (col)
    for j in range(2):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                color="white" if M[i, j] > 0.5 else "black", fontsize=12)
fig.colorbar(im, fraction=0.046, pad=0.04)
plt.tight_layout(); plt.savefig("outputs/miic_confusion_matrix.png", dpi=130); plt.close()
print("wrote miic_confusion_matrix.png")

# ============ Figure 2: 2x3 performance panel ============
fig, ax = plt.subplots(2, 3, figsize=(15, 9))

# ROC
ax[0, 0].plot(fpr, tpr, color=BLUE, lw=2, label=f"AUROC = {roc_auc:.3f}")
ax[0, 0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
ax[0, 0].set_xlabel("False Positive Rate"); ax[0, 0].set_ylabel("True Positive Rate")
ax[0, 0].set_title("ROC Curve"); ax[0, 0].legend(loc="lower right"); ax[0, 0].grid(alpha=0.3)

# PR
ax[0, 1].plot(rec, prec, color=GREEN, lw=2, label=f"AP = {ap:.3f}")
ax[0, 1].set_xlabel("Recall"); ax[0, 1].set_ylabel("Precision")
ax[0, 1].set_title("Precision-Recall Curve"); ax[0, 1].legend(loc="lower left"); ax[0, 1].grid(alpha=0.3)

# Score distribution
ax[0, 2].hist(s[y == 0], bins=40, alpha=0.65, color=BLUE, label="normal", density=True)
ax[0, 2].hist(s[y == 1], bins=40, alpha=0.65, color=ORANGE, label="defect", density=True)
ax[0, 2].axvline(best_t, color="red", ls="--", lw=1.5, label=f"threshold = {best_t:.2f}")
ax[0, 2].set_xlabel("Anomaly score"); ax[0, 2].set_ylabel("Density")
ax[0, 2].set_title("Anomaly-Score Distribution"); ax[0, 2].legend(); ax[0, 2].grid(alpha=0.3)

# Metrics vs threshold
ax[1, 0].plot(ts, P, color=BLUE, lw=2, label="Precision")
ax[1, 0].plot(ts, R, color=ORANGE, lw=2, label="Recall")
ax[1, 0].plot(ts, F, color=GREEN, lw=2, label="F1")
ax[1, 0].axvline(best_t, color="red", ls="--", lw=1.2)
ax[1, 0].set_xlabel("Threshold"); ax[1, 0].set_ylabel("Score")
ax[1, 0].set_title("Precision / Recall / F1 vs Threshold"); ax[1, 0].legend(); ax[1, 0].grid(alpha=0.3)

# Resolution ablation
res = [256, 320, 384]; au = [0.911, 0.930, 0.946]
ax[1, 1].plot(res, au, "-o", color=ACC, lw=2, markersize=8)
for x, v in zip(res, au):
    ax[1, 1].annotate(f"{v:.3f}", (x, v), textcoords="offset points", xytext=(0, 8), ha="center")
ax[1, 1].set_xticks(res); ax[1, 1].set_xlabel("Input resolution (px)"); ax[1, 1].set_ylabel("AUROC")
ax[1, 1].set_title("Input-Resolution Ablation"); ax[1, 1].set_ylim(0.89, 0.96); ax[1, 1].grid(alpha=0.3)

# Per-class score boxplot
bp = ax[1, 2].boxplot([s[y == 0], s[y == 1]], labels=["normal", "defect"], patch_artist=True)
for patch, c in zip(bp["boxes"], [BLUE, ORANGE]):
    patch.set_facecolor(c); patch.set_alpha(0.6)
ax[1, 2].set_ylabel("Anomaly score"); ax[1, 2].set_title("Score Separation by Class"); ax[1, 2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/miic_performance_curves.png", dpi=130, bbox_inches="tight")
plt.close()
print("wrote miic_performance_curves.png")
print(f"AUROC={roc_auc:.4f}  AP={ap:.4f}  best_thr={best_t:.4f}")
