"""
Strip an F5-TTS training checkpoint down to what inference actually needs.

A training checkpoint (~5.4 GB) holds:
  model_state_dict      ~1.35 GB  raw weights          — unused at inference
  ema_model_state_dict  ~1.35 GB  EMA weights          — what F5TTS loads (use_ema=True)
  optimizer_state_dict  ~2.70 GB  Adam moments (2x)    — training only
  scheduler_state_dict, update                         — training only

Output keeps only ema_model_state_dict (~1.35 GB, ~4x smaller), which
f5_tts.infer.utils_infer.load_checkpoint reads directly.

Usage:
  python strip_checkpoint.py <in.pt> <out.pt>
"""

import sys
from pathlib import Path

import torch


def strip(src: Path, dst: Path) -> None:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    if "ema_model_state_dict" not in ckpt:
        sys.exit(f"{src} has no ema_model_state_dict — already stripped or not an F5-TTS checkpoint")

    dropped = [k for k in ckpt if k != "ema_model_state_dict"]
    torch.save({"ema_model_state_dict": ckpt["ema_model_state_dict"]}, dst)

    before, after = src.stat().st_size, dst.stat().st_size
    print(f"Dropped: {', '.join(dropped)}")
    print(f"{before / 1e9:.2f} GB -> {after / 1e9:.2f} GB  ({before / after:.1f}x smaller)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    strip(Path(sys.argv[1]), Path(sys.argv[2]))
