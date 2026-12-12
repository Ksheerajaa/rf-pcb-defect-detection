# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os, csv, time
from PIL import Image
DS = "rf_pcb_dataset"; sz = 512
cache = os.path.join(DS, f"cache{sz}"); os.makedirs(cache, exist_ok=True)
rows = list(csv.DictReader(open(os.path.join(DS, "annotations.csv"))))
t = time.time(); n = 0
for r in rows:
    fp = r["filepath"]
    cp = os.path.join(cache, fp.replace("/", "_").replace("\\", "_"))
    if os.path.exists(cp):
        continue
    Image.open(os.path.join(DS, fp)).convert("RGB").resize((sz, sz)).save(cp, quality=90); n += 1
print(f"cached {n} new images in {time.time()-t:.0f}s, total {len(rows)}")
