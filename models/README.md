# Models

- **`best_int8.pt`** (~20 MB) — the trained pure-torch YOLOv8 weights (ResNet18, 7 classes),
  **int8-quantized** so the file fits GitHub's 25 MB limit. This is what is committed.

## Use it
Restore a normal fp32 checkpoint once after cloning, then run as usual:
```bash
python decompress_model.py          # models/best_int8.pt -> models/best.pt
python yolov8_torch.py --mode predict --weights models/best.pt --source RF_Test --conf 0.2
```

Int8 quantization introduces a tiny weight perturbation; on the real held-out set the
resulting F1 difference is **within the metric's noise band** (see docs Finding #0 — the
real metric is variance-dominated at 11 defect boxes). For best real recall use multi-scale
TTA (`eval_tta.py`). Re-quantize a new model with `quantize_model.py`.
