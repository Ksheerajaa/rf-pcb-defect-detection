# Models

- `best.pt` — trained pure-torch YOLOv8 (ResNet18 backbone, 7 classes), the deliverable.
  Tracked with **Git LFS** (`git lfs pull` to fetch). Load via `yolov8_torch.py`:
  `python yolov8_torch.py --mode predict --weights models/best.pt --source RF_Test`.

Note: real-board F1 is variance-dominated (11 defect boxes) — see docs Finding #0.
Use multi-scale TTA (`eval_tta.py`) for the best real recall.
