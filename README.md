# Cross-Domain Anomaly Detection and Synthetic Data Training for Defect Detection in RF PCBs

Code for detecting manufacturing defects, especially **solder defects**, on real RF/microwave
printed circuit boards when almost no real defect data exists. Two detectors, both written
from scratch in plain PyTorch (no `ultralytics`):

1. **PatchCore** anomaly detection, trained on IC-microscopy images (MIIC) and transferred to RF boards.
2. A **YOLOv8-style detector** (ResNet18 backbone, PAN-FPN neck, anchor-free DFL head) for 7 PCB
   defect classes, trained mainly on a **synthetic RF PCB dataset** and tested on real RF boards.

This repository accompanies the IEEE Access manuscript *"Cross-Domain Anomaly Detection and
Synthetic Data Training for Defect Detection in RF Printed Circuit Boards"*.

<p align="center"><img src="results/figures/real_detections_TTA.png" width="800"><br>
<em>Solder-defect detections on real RF boards (multi-scale TTA). Green dashed boxes are the hand labels.</em></p>

---

## Results

| Task | Metric | Value |
|---|---|---|
| MIIC anomaly detection (PatchCore) | Image-level AUROC | **0.9458** (95% CI 0.926–0.963) |
| Synthetic RF validation, 7 classes | mAP@50 / mAP@50:95 | **0.506 / 0.237** |
| Synthetic RF validation, defective vs normal | Image-level AUC | **0.986** |
| Real held-out RF boards (RF4, RF7, RF8, RF11) | Recall / F1, multi-scale TTA | **0.73 / 0.516** |
| Real held-out RF boards | Region-level AUC (single / TTA / TTA + flip) | **0.828 / 0.849 / 0.912** |

The real test set is small (11 defect boxes on 4 held-out boards), so the real-board numbers
carry wide confidence intervals; the full ROC results are in
[`results/roc/roc_results.json`](results/roc/roc_results.json).

---

## Repository layout

```
.
├── src/                     core models (imported by the scripts below)
│   ├── yolov8_torch.py        YOLOv8-style detector: model, training, inference, `--mode train|predict`
│   ├── patchcore_miic.py      PatchCore anomaly detection on MIIC
│   ├── frcnn_torch.py         Faster R-CNN (MobileNetV3-FPN) comparison baseline
│   └── quantize_model.py      compress a checkpoint to int8 / fp16 for distribution
├── data_prep/               build the training data
│   ├── fetch_rf_normals.py    download CC-licensed RF board photos from Wikimedia Commons (optional)
│   ├── build_rf_dataset.py    render the 7-class synthetic defect dataset
│   ├── make_labels.py         write the hand labels of the 15 real boards -> outputs/rf_real_labels.json
│   ├── augment_real.py        add augmented real boards to training; hold out RF4/7/8/11 as the real test set
│   └── precache.py            cache resized images for faster training
├── evaluation/              evaluate the trained detector
│   ├── eval_rf.py             synthetic validation mAP per class
│   ├── eval_real.py           real held-out boards, single view
│   ├── eval_tta.py            real held-out boards, multi-scale TTA (the paper's main result)
│   ├── eval_wbf.py            weighted box fusion comparison
│   └── rf_performance_graphs.py  PR / F1 curves and confusion matrix
├── miic/                    PatchCore supporting scripts (metrics, graphs, heatmap panels, inference on new images)
├── paper/                   analysis and figures added for the IEEE Access revision
│   ├── roc_dump.py            run the detector once and save all scores (no training)
│   ├── roc_analysis.py        ROC curves, AUC and bootstrap / Wilson CIs -> results/roc/
│   └── figures/               architecture diagram (arch_fig.py) and figure clean-up helpers
├── tools/decompress_model.py  restore models/best.pt from the compressed weights
├── models/                  trained detector weights (see "Trained weights")
├── RF_Test/                 15 real RF board photos
├── rf_pcb_dataset/          class list + 25 Creative-Commons RF board photos used as synthesis backgrounds
├── results/                 figures, metric CSVs, real-board labels, ROC results
├── results_v2/              outputs of the experimental v2 work
├── docs/                    full project write-up (.md and .docx)
└── experimental/v2/         work in progress: 8-class RF-specific taxonomy and k-fold training (not used in the paper)
```

Run every command **from the repository root**. Scripts outside `src/` locate the root
themselves, so they also work when launched from another folder.

---

## Installation

```bash
git clone <your-repo-url> && cd <repo>
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # match your CUDA version, or omit for CPU
pip install -r requirements.txt
```

Checked with Python 3.13 and PyTorch 2.x (CPU). Training was done on a 4 GB laptop GPU (RTX 2050);
inference and evaluation also run on CPU.

## Trained weights

| File | Size | Notes |
|---|---|---|
| `models/best_fp16.pt` | ~40 MB | exact model used in the paper; reproduces R 0.727 / F1 0.516 with TTA |
| `models/best_int8.pt` | ~20 MB | smaller int8 copy; real-board F1 differs slightly (≈0.42–0.47) |

Restore a normal fp32 checkpoint once after cloning (uses the fp16 file when present):

```bash
python tools/decompress_model.py        # -> models/best.pt
```

The evaluation scripts load `runs_rf/best.pt` if you have trained your own model, otherwise
`models/best.pt`. Set `WEIGHTS=path/to/file.pt` to use another checkpoint.

---

## Usage

### Reproduce the real-board result with the shipped model

```bash
python tools/decompress_model.py
python data_prep/make_labels.py       # real-board hand labels -> outputs/rf_real_labels.json
python evaluation/eval_tta.py         # TTA 384+512: best F1 0.516 (P 0.400, R 0.727)
python evaluation/eval_real.py        # single-view sweep over confidence thresholds
```

### Detect defects on your own images

```bash
python src/yolov8_torch.py --mode predict --weights models/best.pt --source path/to/images --conf 0.2
# annotated images are written to runs_rf/predict/
```

### Rebuild the synthetic dataset and retrain

```bash
python data_prep/fetch_rf_normals.py  # optional: more CC-licensed RF boards
python data_prep/build_rf_dataset.py  # -> rf_pcb_dataset/images, masks, labels, annotations.csv
python data_prep/make_labels.py
python data_prep/augment_real.py      # adds 132 augmented real images, holds out RF4/7/8/11
python data_prep/precache.py
python src/yolov8_torch.py --mode train --epochs 20 --imgsz 384 --batch 4 --workers 0
python evaluation/eval_rf.py          # synthetic per-class mAP
python evaluation/eval_tta.py         # real held-out boards
```

`build_rf_dataset.py` reads `NORMAL_AUG` and `DEFECT_PER_SRC` from the environment to control
the dataset size.

### PatchCore on MIIC

Download the MIIC dataset (Microscopic Images of Integrated Circuits, ICIP 2021) and place
`Anomaly_train/` and `Anomaly_test/` under `data/`. Then:

```bash
IMG_SIZE=384 python src/patchcore_miic.py         # writes outputs/scores.npy, y_true.npy, results.csv
python miic/miic_performance_graphs.py            # ROC / PR curves and confusion matrix
python miic/miic_infer.py --input RF_Test         # anomaly heatmaps on the real RF boards
```

### ROC / AUC analysis (paper, Section VIII-D)

Needs the synthetic dataset (above), the MIIC scores and the real-board labels:

```bash
python paper/roc_dump.py                          # detector scores -> outputs/roc_raw.json
python paper/roc_analysis.py --out-dir results/roc  # -> roc_results.json, fig_roc.png
```

### Faster R-CNN comparison

```bash
python src/frcnn_torch.py --help
```

---

## Defect classes

`missing_hole · mouse_bite · open_circuit · short · spur · spurious_copper · solder_defect`

The first six follow the PKU PCB defect scheme and are rendered with distinct colour and shape
signatures; `solder_defect` is rendered as realistic silver-grey solder to match the
hand-soldered RF boards.

<p align="center">
<img src="results/figures/_class_preview.png" width="360">
<img src="results/figures/_solder_preview.png" width="430"></p>

---

## Data

- **RF_Test/**: 15 photos of real RF boards collected by the authors. Hand labels (26 solder
  defects on 8 boards) are in `data_prep/make_labels.py` and `results/metrics/rf_real_labels.json`.
- **rf_pcb_dataset/_sources/web/**: Creative-Commons RF board photos from Wikimedia Commons,
  used only as defect-free backgrounds. Sources and licenses are in
  `rf_pcb_dataset/_sources/provenance.csv` (CC BY-SA images need attribution if redistributed).
- **MIIC**: not included; obtain it from its original release. It has its own non-commercial
  research license.

## Experimental v2

`experimental/v2/` holds later, unfinished work on an 8-class RF-specific taxonomy
(solder blobs, oxidation, trace cracks, missing screws, coil defects) with k-fold training.
It is not used in the paper and its k-fold results are not yet meaningful.

## Citation

If you use this code, please cite the paper (details will be added on publication).

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). Images in
`rf_pcb_dataset/_sources/` keep their original Creative-Commons licenses.
