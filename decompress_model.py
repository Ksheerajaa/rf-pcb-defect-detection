"""Restore a normal fp32 checkpoint from the int8-quantized file (run once after clone)."""
import torch, os, sys
from quantize_model import dequantize
src = sys.argv[1] if len(sys.argv) > 1 else "models/best_int8.pt"
dst = sys.argv[2] if len(sys.argv) > 2 else "models/best.pt"
torch.save(dequantize(torch.load(src, map_location="cpu")), dst)
print(f"restored {dst} ({os.path.getsize(dst)/1e6:.1f} MB) from {src}")
