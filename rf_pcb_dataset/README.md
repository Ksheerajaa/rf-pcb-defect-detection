# RF-PCB Synthetic Defect Dataset

The image data is **regenerated**, not committed. To build it:

```bash
python ../build_rf_dataset.py     # synthesize 7-class defects on the boards in _sources/ + RF_Test/
python ../augment_real.py         # add augmented real boards; hold out RF4/7/8/11 as real test
python ../_precache.py            # cache resized images for fast training
```

Committed here:
- `classes.txt` — the 7 defect class names (index order).
- `_sources/` — 22 Creative-Commons RF/microwave board photos (normal boards used as the
  synthesis base) + `_sources/provenance.csv` (source URLs and licenses; attribution
  required for CC BY-SA images if redistributed).

Real board photos are in `../RF_Test/` (15 images). Hand labels for the real boards are in
`../results/metrics/rf_real_labels.json`.
