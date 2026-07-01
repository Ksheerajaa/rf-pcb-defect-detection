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
