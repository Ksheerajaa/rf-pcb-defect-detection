"""Compress the trained weights to int8 (per-tensor scale) so the file fits GitHub's
25 MB limit. Large conv tensors -> int8 + scale; small tensors (BN/bias) -> fp16.
Reversible: tools/decompress_model.py restores a normal fp32 checkpoint for inference."""
import torch, os, sys

def quantize(sd):
    out = {}
    for k, v in sd.items():
        if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 4096:
            s = (v.abs().max() / 127.0).clamp(min=1e-12)
            out[k] = {"q": (v / s).round().clamp(-127, 127).to(torch.int8), "s": s.float()}
        elif torch.is_tensor(v) and v.is_floating_point():
            out[k] = v.half()
        else:
            out[k] = v
    return out

def dequantize(sd):
    out = {}
    for k, v in sd.items():
        if isinstance(v, dict) and "q" in v:
            out[k] = v["q"].float() * v["s"]
        elif torch.is_tensor(v) and v.dtype == torch.float16:
            out[k] = v.float()
        else:
            out[k] = v
    return out

if __name__ == "__main__":
    # usage: python src/quantize_model.py [src.pt] [dst.pt]
    src = sys.argv[1] if len(sys.argv) > 1 else "runs_rf/best.pt"
    dst = sys.argv[2] if len(sys.argv) > 2 else "runs_rf/best_int8.pt"
    torch.save(quantize(torch.load(src, map_location="cpu")), dst)
    print(f"{src} ({os.path.getsize(src)/1e6:.1f} MB) -> {dst} ({os.path.getsize(dst)/1e6:.1f} MB)")
