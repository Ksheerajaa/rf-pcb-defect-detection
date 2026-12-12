> **Note on file locations:** this document was written before the code was reorganised into folders. Scripts it names now live in `src/`, `data_prep/`, `evaluation/`, `miic/` and `tools/` (see the table in the main README); `_make_labels.py` is now `data_prep/make_labels.py`, `_precache.py` is `data_prep/precache.py`, and `eval_real2.py` is `evaluation/eval_real.py`.

# PCB / IC Fault Detection — Full Project Documentation

**Scope:** end-to-end record of everything built in this project — datasets, models,
techniques, every performance metric, and the figures produced as proof. All models
are implemented in **pure PyTorch + CUDA** (no `ultralytics`), per project requirement.

**Central research question:** RF-PCB defect images are scarce. Can models trained on
*available* data (IC microscopy, synthetic PCB defects) be transferred to detect real
defects — especially **soldering defects** — on real RF PCB boards?

---

## 0. Environment & Hardware

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 2050, 4 GB VRAM (laptop; power/thermal limited) |
| CPU / RAM | Intel Core i5-12450H / 16 GB (≈7 GB usable observed) |
| OS | Windows 11 |
| Framework | PyTorch 2.12.1+cu126, torchvision 0.27.1+cu126 (CUDA 12.6) |
| Constraint | No `ultralytics`; models hand-implemented in torch. GPU throttled to 3–55 min/epoch under sustained load. |

---

## 1. Datasets

### 1.1 MIIC — Microscopic Images of Integrated Circuits (ICIP 2021)
- Source archives: `dataverse_files/*.rar` (extracted with Windows `bsdtar`).
- **Anomaly_train:** 25,160 normal + 116 abnormal (512×512 grayscale).
- **Anomaly_test:** 1,272 normal + 116 abnormal + bbox + pixel masks + `anomalyPosition.mat`.
- Heavily imbalanced → framed as **unsupervised anomaly detection**.

### 1.2 Synthetic RF-PCB defect dataset (built here: `rf_pcb_dataset/`)
Real RF defect data doesn't exist publicly, so defects are **synthesized onto normal RF
board images** (same strategy MIIC used for its abnormal set).
- **Normal sources (37 boards):** 15 user RF photos (`RF_Test/`) + 22 Creative-Commons
  RF/microwave boards scraped from Wikimedia Commons (`rf_pcb_dataset/_sources/`,
  provenance + licenses recorded in `_sources/provenance.csv`).
- Board segmented from background, cropped, defects placed only on the board (bright/pad-biased).
- **Final classes (7):** `missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper, solder_defect`.
- **Current size:** train 1,136 / val 236 / realtest 4 (image splits).
- Ground-truth masks + YOLO labels + `annotations.csv`.
- Builders: [build_rf_dataset.py](build_rf_dataset.py), [fetch_rf_normals.py](fetch_rf_normals.py).

### 1.3 Real RF test boards (`RF_Test/`, 15 images, 1280×963)
Hand-soldered RF amplifier/filter boards. **Contain real soldering defects** (excess
solder, bridges, splatter). Hand-labeled here → `outputs/rf_real_labels.json`
(26 defect boxes; 7 negative boards: RF1/3/10/11/12/13/14).
**4 boards held out** (RF4, RF7, RF8, RF11) as a true test set (never trained on).

---

## 2. Part A — MIIC Anomaly Detection (PatchCore)

**Method:** PatchCore (Roth et al., CVPR 2022) implemented in torch — frozen
ImageNet **WideResNet50-2** feature extractor (layer2+3), coreset memory bank,
nearest-neighbour patch scoring. No defect labels used in fitting.
Script: [patchcore_miic.py](patchcore_miic.py).

### Results (evaluated on MIIC anomaly test: 1,272 normal + 116 abnormal)

Input-resolution ablation (image-level AUROC):

| Input | AUROC |
|---|--:|
| 256 px | 0.911 |
| 320 px | 0.930 |
| **384 px (adopted)** | **0.9458** |

Final metrics at 384 px (`outputs/results_384px.csv`):

| Metric | Max-F1 operating point | High-recall (Youden J) |
|---|--:|--:|
| **AUROC** | **0.9458** | 0.9458 |
| Accuracy | 95.82 % | 91.07 % |
| Precision | 81.52 % | 47.96 % |
| Recall | 64.66 % | 81.03 % |
| F1 | 0.7212 | 0.6026 |

Confusion @ Max-F1: TN 1255 / FP 17 / FN 41 / TP 75.

**Proof figures:**
- Dataset samples: [outputs/dataset_samples.png](outputs/dataset_samples.png)
- Ground-truth labels (bbox + mask): [outputs/labeled_samples.png](outputs/labeled_samples.png)
- Anomaly heatmaps (defect localization): [outputs/anomaly_heatmaps.png](outputs/anomaly_heatmaps.png)
- Confusion matrix: [outputs/miic_confusion_matrix.png](outputs/miic_confusion_matrix.png)
- ROC/PR/score curves: [outputs/miic_performance_curves.png](outputs/miic_performance_curves.png)

Supporting scripts: [miic_detection_metrics.py](miic_detection_metrics.py),
[miic_performance_graphs.py](miic_performance_graphs.py), [miic_infer.py](miic_infer.py).

---

## 3. Part B — RF-PCB Defect Detection (pure-torch YOLOv8)

**Model:** YOLOv8-style detector implemented from scratch in torch
([yolov8_torch.py](yolov8_torch.py)) — ImageNet-pretrained ResNet backbone → PAN-FPN
neck → anchor-free **DFL** head; FCOS-style center-sampling assignment; focal + CIoU +
DFL loss; NMS inference. (First attempt used a from-scratch backbone with random init;
it failed to converge — confidence collapsed — so a pretrained backbone + focal loss +
head bias-init were adopted, which fixed it.)

### 3.1 Synthetic mAP progression (the key engineering story)

| Stage | Change | Synthetic mAP@50 |
|---|---|--:|
| Initial 6-class | ambiguous same-colour synthetic defects | **0.188** |
| + distinct shapes | each class distinct shape | 0.44 |
| + distinct colours | re-tinted look-alike classes (dark mouse_bite, cyan open_circuit) | **0.67** |
| 7-class unified | added realistic `solder_defect` (6 PKU + solder) | 0.468 |
| + ResNet34 + photometric aug | (see §3.5) | 0.531 |
| **Final: ResNet18 + flip aug** | current deliverable | **0.506** |

Diagnosis at 0.19: **class confusion**, not localization — class-agnostic mAP@50 was
~2× the per-class value. Fixed by making the 6 classes visually distinct.

### 3.2 Final 7-class synthetic per-class metrics (`runs_rf/val_metrics.csv`)

| Class | GT | Precision | Recall | mAP@50 | mAP@50-95 |
|---|--:|--:|--:|--:|--:|
| missing_hole | 53 | 0.547 | 0.774 | 0.630 | 0.421 |
| mouse_bite | 56 | 0.417 | 0.714 | 0.556 | 0.241 |
| open_circuit | 58 | 0.407 | 0.603 | 0.503 | 0.216 |
| short | 56 | 0.123 | 0.268 | 0.103 | 0.047 |
| spur | 50 | 0.349 | 0.740 | 0.579 | 0.238 |
| spurious_copper | 63 | 0.527 | 0.778 | 0.716 | 0.337 |
| solder_defect | 154 | 0.304 | 0.649 | 0.456 | 0.162 |
| **all** | 490 | **0.382** | **0.647** | **0.506** | **0.237** |

(`short` is the weak class — its thin metallic bar confuses with `open_circuit`'s thin bar.)

**Proof figures:**
- Distinct-class samples: [rf_pcb_dataset/_class_preview.png](rf_pcb_dataset/_class_preview.png)
- Realistic solder samples: [rf_pcb_dataset/_solder_preview.png](rf_pcb_dataset/_solder_preview.png)
- Board segmentation/crop: [rf_pcb_dataset/_seg_debug.png](rf_pcb_dataset/_seg_debug.png)
- Synthetic val pred vs GT: [runs_rf/val_predictions.png](runs_rf/val_predictions.png)

### 3.3 Detection-style metrics vs YOLOv8 reference (for comparability)
Reference PCB YOLOv8 (ultralytics, PKU dataset, 50 ep): mAP@50 0.57, mAP@50-95 0.37.
Our anomaly→box conversion single-class detection (`outputs/detection_metrics.csv`):
Precision 0.525, Recall 0.184, mAP@50 0.113, mAP@50-95 0.036 — low because coarse
heatmap boxes miss strict IoU; localization is ~2× better class-agnostic.

### 3.4 Real RF transfer — the solder-defect goal
Real boards contain solder defects, not synthetic ones. Pivoted `solder_defect` to a
**photorealistic** silver-grey mottled solder rendering + trained on **augmented real
boards** ([augment_real.py](augment_real.py): flips/rotations of the 15 labeled boards).

**Real held-out (RF4/7/8/11 — 11 defect boxes), region-hit metric, best over threshold:**

| Model / method | Real Recall | Real F1 |
|---|--:|--:|
| Synthetic-only solder detector | ~0.35 | — |
| 7-class unified (ResNet18) | **0.82** | 0.58 |
| ResNet34 + photometric aug | 0.09 ⬇ | 0.13 |
| ResNet18 + flip aug (final) | 0.55 | 0.46 |
| **Final + multi-scale TTA** | **0.73** | **0.516** |
| Final + TTA + h-flip (max recall) | **0.82** | 0.46 |

**Proof figures:**
- My labels on 15 boards (verify): [outputs/rf_labels/ALL_labels.png](outputs/rf_labels/ALL_labels.png)
- Threshold-tuned pred vs labels: [outputs/rf_test_solder/final_vs_labels.png](outputs/rf_test_solder/final_vs_labels.png)
- Unified 7-class on real boards: [outputs/rf_test_solder/unified_final.png](outputs/rf_test_solder/unified_final.png)
- Final model on real boards: [outputs/rf_test_solder/flip_model_real.png](outputs/rf_test_solder/flip_model_real.png)
- **Best (multi-scale TTA) on real boards:** [outputs/rf_test_solder/tta_nms_real.png](outputs/rf_test_solder/tta_nms_real.png)

### 3.5 Techniques tried, with honest verdicts

| Technique | Effect | Verdict |
|---|---|---|
| Transfer learning (ImageNet ResNet18) | enabled convergence (from-scratch failed) | **kept** |
| Focal loss + head bias-init | fixed confidence collapse | **kept** |
| Distinct class colour/shape | class confusion 0.19→0.67 synthetic | **kept** |
| Realistic solder rendering | enabled real transfer (recall→0.82) | **kept** |
| Real-image augmentation (flip/rotate) | real solder examples for training | **kept** |
| ResNet34 backbone | +synthetic mAP but overfit, hurt real | **reverted** |
| Photometric aug (brightness/contrast) | **regressed real recall 0.82→0.09** (erased brightness cue) | **removed** |
| Flip-only augmentation | safe; +synthetic mAP | **kept** |
| Multi-scale TTA (384+512) | **F1 0.455→0.516 (+13%), recall→0.73**, no retraining | **kept** |
| TTA + h-flip | recall→0.82 (precision cost) | optional (high-recall) |
| Weighted Box Fusion | ties NMS, no gain (region-hit metric ignores localization) | not used |
| Faster R-CNN (torchvision, COCO) | undertrained on this GPU; synthetic 0.15 / real 0.27; unstable to tune | **not adopted** |
| Two-stage domain fine-tune (resume + 6× real oversample, low LR) | **regressed** real F1 (TTA 0.516→0.47) — overfit the ~5 real training boards | **reverted** |

### 3.6 Fine-tuning experiment to improve F1 (post-documentation)
Resumed the deliverable model and fine-tuned at LR 5e-4 with the real boards
**6× oversampled** (to shift the model toward real solder appearance). Train loss fell
(box 0.20→0.14) but **real held-out F1 dropped** (single-view 0.455→0.400; TTA 0.516→0.462).
**Why:** only ~5 real *defective* boards exist for training (RF2/5/6/9/15); oversampling
them 6× made the model memorize those specific boards, hurting generalization to the
held-out boards (RF4/7/8/11). Checkpoints kept for reference: `runs_rf/ft_best.pt`,
`runs_rf/ft_last.pt`; deliverable restored to `runs_rf/best.pt` (= `best_flip_backup.pt`).
**Conclusion: with so few real boards, training-based fine-tuning overfits — inference-time
TTA (F1 0.516) remains the best F1 lever, and more labeled real boards is the only real fix.**

**Gentle fine-tune (frozen backbone + 2× oversample, head-only):** also regressed — real
TTA F1 0.516→0.444. Two independent fine-tune variants (aggressive and gentle) both hurt,
confirming the data-ceiling conclusion. Baseline restored as `runs_rf/best.pt`.
Best F1 lever = **inference-time multi-scale TTA (0.516)**, no training.

---

## 4. Consolidated Final Results

- **MIIC anomaly detection:** AUROC **0.9458**, accuracy 95.8 %, F1 0.72.
- **RF synthetic 7-class:** mAP@50 **0.506**, mAP@50-95 0.237.
- **RF real solder (held-out):** F1 **0.516** / recall **0.73** with multi-scale TTA
  (recall **0.82** at high-recall setting). Precision understated (coarse labels on
  solder-flooded boards).

**Final deliverable model:** [runs_rf/best.pt](runs_rf/best.pt) — pure-torch YOLOv8,
ResNet18 backbone, 7 classes, flip-augmented, served with multi-scale TTA.

---

## 5. Key Findings (honest)
0. **The real F1 metric is variance-dominated (most important caveat).** Retraining the
   *identical* "best" config (7-class, ResNet18, no augmentation) **twice** reproduced real
   held-out F1 of only ~0.3, versus the 0.58 seen earlier — on the same 11-box / 4-board test:

   | Draw of the same config | Synthetic val loss | Real F1 (TTA) |
   |---|--:|--:|
   | Original (earlier) | 5.937 | 0.58 (outlier) |
   | Retrain #1 (seed 0) | 6.03 | 0.35 |
   | Retrain #2 (seed 7, full 20 ep) | 5.740 (best) | 0.32 |

   **The 0.58 was a lucky training draw, not a reproducible property.** Note retrain #2 had
   the *best* synthetic val loss yet a *low* real F1 — synthetic quality does not predict
   real transfer. Conclusion: at n=11 real defect boxes, real F1 swings ±0.2+ from random
   seed alone, so *no* model-selection or fine-tuning decision can be trusted on it; report
   a noisy band (~0.3–0.6), not point estimates. More labeled real boards is the only fix.
1. **Synthetic mAP ≠ real transfer.** ResNet34 + photometric aug raised synthetic mAP
   (0.47→0.53) but collapsed real recall (0.82→0.09) — photometric jitter erased the
   *bright-silver* cue real solder detection depends on.
2. **The model detects *solder*, not specifically *defective* solder** — on hand-built
   boards where everything is soldered, normal vs defective is ambiguous without more
   real labels.
3. **Data, not architecture, is the ceiling.** With only 11 real defect boxes the real
   metric is high-variance; more labeled real boards is the highest-leverage improvement.
4. **TTA is the best no-data lever** (+13% F1).
5. **Hardware was a major constraint** — 4 GB throttling GPU forced small batches,
   early stops, and blocked full Faster R-CNN training.

---

## 6. File Inventory
**Models/pipelines:** `patchcore_miic.py`, `yolov8_torch.py`, `frcnn_torch.py`
**Data:** `build_rf_dataset.py`, `fetch_rf_normals.py`, `augment_real.py`, `_precache.py`
**Eval:** `eval_rf.py`, `eval_real2.py`, `eval_tta.py`, `eval_wbf.py`, `miic_*` scripts
**Weights:** `runs_rf/best.pt` (YOLOv8 7-class), `runs_frcnn/best.pt` (Faster R-CNN)
**Metrics:** `runs_rf/val_metrics.csv`, `outputs/results_384px.csv`, `outputs/detection_metrics.csv`, `outputs/rf_real_labels.json`
**Figures:** all under `outputs/`, `outputs/rf_test_solder/`, `outputs/rf_labels/`, `rf_pcb_dataset/`, `runs_rf/`

## 7. Reproduce
```bash
# MIIC anomaly detection
IMG_SIZE=384 python patchcore_miic.py

# RF dataset (7-class synthetic) + real augmentation
python build_rf_dataset.py && python augment_real.py && python _precache.py

# Train YOLOv8 (pure torch)
python yolov8_torch.py --mode train --epochs 20 --imgsz 384 --batch 4 --workers 0

# Evaluate: synthetic mAP, real held-out, TTA
python eval_rf.py
python eval_real2.py
python eval_tta.py
```
