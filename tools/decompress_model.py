"""Restore a normal fp32 checkpoint (models/best.pt) from the compressed weights in models/ (run once after cloning).

models/best_fp16.pt (~40 MB) is the exact model used in the paper (reproduces its real-board numbers).
models/best_int8.pt (~20 MB) is a smaller int8 copy whose real-board F1 differs slightly.
usage: python tools/decompress_model.py [src] [dst]     (default src: best_fp16.pt if present, else best_int8.pt)"""
# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import torch, os, sys
from quantize_model import dequantize
src = sys.argv[1] if len(sys.argv) > 1 else ("models/best_fp16.pt" if os.path.exists("models/best_fp16.pt") else "models/best_int8.pt")
dst = sys.argv[2] if len(sys.argv) > 2 else "models/best.pt"
torch.save(dequantize(torch.load(src, map_location="cpu")), dst)
print(f"restored {dst} ({os.path.getsize(dst)/1e6:.1f} MB) from {src}")
