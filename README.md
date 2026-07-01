# RF-PCB Fault Detection — Cross-Domain Transfer Study

Detecting manufacturing defects — especially **soldering defects** — on real RF/microwave
PCBs, when almost no real defect data exists. Two detectors, both implemented **from scratch
in pure PyTorch + CUDA (no `ultralytics`)**:

1. **PatchCore** anomaly detection on IC-microscopy images (MIIC).
2. **YOLOv8-style** object detector (ResNet backbone → PAN-FPN → anchor-free DFL head) for
   7 PCB defect classes, trained on a **synthetic RF-PCB dataset** and transfer-tested on
   real RF boards.

> **Research question:** RF-PCB defect images are scarce. Can models trained on *available*
> proxy data (IC microscopy, synthetic PCB defects) transfer to real RF boards?

---

## Headline Results

| Task | Metric | Value |
|---|---|---|
| MIIC anomaly detection (PatchCore) | Image-level **AUROC** | **0.9458** (Acc 95.8%, F1 0.72) |
| RF synthetic 7-class detection (YOLOv8) | **mAP@50 / mAP@50-95** | **0.506 / 0.237** |
| RF real solder detection (held-out) | **F1 / Recall** (multi-scale TTA) | 0.52 / 0.73 *(see caveat)* |

> ⚠️ **Honest caveat:** the real test set is only **11 defect boxes / 4 boards**, so the real
> F1 is **variance-dominated** — retraining the same config gives F1 anywhere in ~0.3–0.6.
> Treat real numbers as a noisy band, not point estimates. The synthetic mAP and MIIC AUROC
> are stable. See [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md) (Finding #0).

<p align="center"><img src="results/figures/real_detections_TTA.png" width="800"><br>
<em>Solder-defect detections on real RF boards (multi-scale TTA). Green dashed = labels.</em></p>

<p align="center"><img src="results/figures/anomaly_heatmaps.png" width="800"><br>
<em>PatchCore anomaly heatmaps on MIIC IC-microscopy images.</em></p>

---

## Repository Structure

```
.
├── yolov8_torch.py         # pure-torch YOLOv8 (model + train + inference)
├── patchcore_miic.py       # PatchCore anomaly detection (MIIC)
├── frcnn_torch.py          # Faster R-CNN comparison (torchvision, COCO-pretrained)
├── build_rf_dataset.py     # synthetic 7-class RF-PCB dataset generator
├── fetch_rf_normals.py     # scrape CC-licensed RF board images (Wikimedia)
├── augment_real.py         # augment the 15 real boards into training data
├── _precache.py            # resize-cache images for fast training
├── eval_rf.py              # synthetic-val mAP (per class)
├── eval_real2.py           # real held-out evaluation
├── eval_tta.py             # multi-scale test-time augmentation
├── eval_wbf.py             # weighted box fusion (comparison)
├── _make_labels.py         # render/store the hand labels for the 15 real boards
├── miic_*.py               # MIIC supporting scripts (metrics, graphs, inference panels)
├── RF_Test/                # 15 real RF board photos (with real solder defects)
├── rf_pcb_dataset/
│   ├── classes.txt         # 7 defect classes
│   └── _sources/           # 22 CC-licensed RF board images + provenance.csv
├── models/best_int8.pt     # trained YOLOv8 weights, int8-quantized (~20 MB)
├── decompress_model.py     # restore models/best.pt (fp32) from the int8 file
├── results/
│   ├── figures/            # key result figures
│   └── metrics/            # metric CSVs + real labels JSON
└── docs/                   # full documentation (.md + .docx)
```

The generated synthetic dataset (~1,200 images) is **not** committed — it is regenerated from
`RF_Test/` + `rf_pcb_dataset/_sources/` by `build_rf_dataset.py` (see Usage).

---

## Defect Classes (7)

`missing_hole · mouse_bite · open_circuit · short · spur · spurious_copper · solder_defect`

The first six follow the PKU PCB-DATASET scheme (synthesized with distinct colour/shape
signatures); `solder_defect` is rendered as photorealistic silver-grey solder to match the
real hand-soldered RF boards.

<p align="center">
<img src="results/figures/_class_preview.png" width="360">
<img src="results/figures/_solder_preview.png" width="430"><br>
<em>Left: the 6 distinct synthetic PKU classes. Right: realistic synthetic solder defects.</em></p>

---

## Installation

```bash
python -m venv venv && source venv/bin/activate      # (Windows: venv\Scripts\activate)
pip install -r requirements.txt
# CUDA build of torch (match your CUDA version), e.g. cu126:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

The trained weights ship **int8-quantized** as `models/best_int8.pt` (~20 MB). Restore the
usable fp32 checkpoint once:
```bash
python decompress_model.py           # models/best_int8.pt -> models/best.pt
```

---

## Usage

```bash
# 1) Build the synthetic RF dataset (fetch CC normals, synthesize defects, augment real)
python fetch_rf_normals.py          # optional: add more CC-licensed RF boards
python build_rf_dataset.py          # -> rf_pcb_dataset/images, masks, labels, annotations.csv
python augment_real.py              # merge augmented real boards + hold out RF4/7/8/11
python _precache.py                 # cache resized images

# 2) Train the pure-torch YOLOv8
python yolov8_torch.py --mode train --epochs 20 --imgsz 384 --batch 4 --workers 0

# 3) Evaluate
python _make_labels.py              # write the real-board hand labels -> outputs/rf_real_labels.json
python eval_rf.py                   # synthetic per-class mAP
python eval_real2.py                # real held-out (single view)
python eval_tta.py                  # real held-out with multi-scale TTA (best)

# 4) Predict on your own images (run decompress_model.py first if you haven't)
python yolov8_torch.py --mode predict --weights models/best.pt --source RF_Test --conf 0.2

# MIIC anomaly detection (needs the MIIC dataset — see Data)
IMG_SIZE=384 python patchcore_miic.py
```

---

## Methods & Key Techniques (with verdicts)

| Technique | Verdict |
|---|---|
| Transfer learning (ImageNet ResNet18 backbone) | ✅ enabled convergence (from-scratch failed) |
| Focal loss + detection-head bias init | ✅ fixed confidence collapse |
| Distinct class colour/shape signatures | ✅ synthetic mAP 0.19 → 0.67 (fixed class confusion) |
| Realistic solder rendering + real-board augmentation | ✅ enabled real solder transfer |
| Multi-scale Test-Time Augmentation | ✅ best inference-time F1 lever (+~13%) |
| ResNet34 backbone / photometric augmentation | ❌ raised synthetic mAP but hurt real transfer |
| Weighted Box Fusion | ➖ ties NMS on region-hit metric |
| Faster R-CNN (COCO-pretrained) | ➖ under-trained on 4 GB GPU; not adopted |
| Training-based fine-tuning (oversample real) | ❌ overfits the ~5 real boards; regressed |

Full technique-by-technique analysis, all metrics, and figures:
**[docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md)** / **[.docx](docs/PROJECT_DOCUMENTATION.docx)**.

---

## Key Findings

1. **Real F1 is variance-dominated** at 11 defect boxes — the top result to report honestly;
   more labeled real boards is the only reliable improvement.
2. **Synthetic mAP ≠ real transfer** — techniques that raise synthetic mAP can hurt real
   performance (e.g. photometric augmentation erased the bright-silver solder cue).
3. **Data, not architecture, is the ceiling** for the real-world task.
4. **TTA is the best no-data F1 lever.**

---

## Data

- **MIIC** (Microscopic Images of Integrated Circuits, ICIP 2021) — obtain from the original
  dataverse release; place `Anomaly_train/`, `Anomaly_test/` under `data/`.
- **RF_Test/** — 15 real RF board photos (included).
- **rf_pcb_dataset/_sources/** — 22 Creative-Commons RF board images (included; licenses in
  `_sources/provenance.csv`, mostly CC BY-SA — attribution required if redistributed).

---

## Hardware

Developed on an NVIDIA RTX 2050 (4 GB, laptop; power/thermal-limited). All training uses small
batches and OOM-resilient loops to fit 4 GB.

## License

Code: MIT (see [LICENSE](LICENSE)). Included Wikimedia images retain their original CC licenses
(see `rf_pcb_dataset/_sources/provenance.csv`). MIIC data is subject to its own non-commercial
research license.
