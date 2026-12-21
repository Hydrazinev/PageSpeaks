"""
Second-pass speaker check with ECAPA (SpeechBrain), which separates similar voices
far better than resemblyzer. Use after 1_prepare_voice.py when interviewers leak in.

Each clip is split into 3 s windows; a clip is kept only if EVERY window matches the
target voice (so a clip where the interviewer speaks for a moment is dropped).

The target centroid is bootstrapped from one "anchor" recording where the target
dominates: start from the mean of its windows, then repeatedly keep the closest half
and re-average, which converges on the majority speaker.

Usage:
  python rescore_speaker.py <slug> <source_dir> <anchor.mp3 filename> [--apply THRESH]
Without --apply: prints the score distribution so a threshold can be chosen.
With --apply: moves rejected clips to dataset/<slug>/rejected/ and rewrites metadata.csv.
"""

import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

WIN = 3.0
slug, source_dir, anchor = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
apply_thr = float(sys.argv[sys.argv.index("--apply") + 1]) if "--apply" in sys.argv else None

base = Path(__file__).parent / "dataset" / slug
wavs = sorted((base / "wavs").glob(f"{slug}_*.wav"))
sources = sorted(p.name for p in source_dir.glob("*.mp3"))   # same order as 1_prepare_voice.py
src_of = lambda w: sources[int(w.stem.rsplit("_", 1)[1]) // 10000]

enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                     savedir=str(Path.home() / ".cache/spkrec-ecapa"))


def window_embs(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    x = torch.from_numpy(x)
    if sr != 16000:
        x = torchaudio.functional.resample(x, sr, 16000)
    n = int(WIN * 16000)
    segs = [x[i:i + n] for i in range(0, max(len(x) - n, 0) + 1, n)] or [x]
    with torch.no_grad():
        e = enc.encode_batch(torch.stack([torch.nn.functional.pad(s, (0, n - len(s))) for s in segs])).squeeze(1)
    e = torch.nn.functional.normalize(e, dim=-1)
    return e.cpu().numpy()


cache = base / "ecapa_windows.npz"
if cache.exists():
    data = np.load(cache, allow_pickle=True)
    embs = list(data["embs"])
else:
    embs = []
    for i, w in enumerate(wavs):
        embs.append(window_embs(w))
        if i % 200 == 0:
            print(f"  embedded {i}/{len(wavs)}", flush=True)
    np.savez(cache, embs=np.array(embs, dtype=object))

# Bootstrap centroid from the anchor recording
anchor_w = np.concatenate([e for e, w in zip(embs, wavs) if src_of(w) == anchor])
c = anchor_w.mean(0); c /= np.linalg.norm(c)
for _ in range(6):
    s = anchor_w @ c
    top = anchor_w[s >= np.median(s)]
    c = top.mean(0); c /= np.linalg.norm(c)

scores = np.array([(e @ c).min() for e in embs])
print(f"\n{len(wavs)} clips. Min-window similarity to target (ECAPA):")
for t in (0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
    keep = scores >= t
    hours = sum(sf.info(w).duration for w, k in zip(wavs, keep) if k) / 3600
    print(f"  >= {t:.2f}: {keep.sum():5d} clips, {hours:5.2f} h")
hist, edges = np.histogram(scores, bins=20, range=(0, 1))
print("histogram:", " ".join(f"{edges[i]:.2f}:{h}" for i, h in enumerate(hist) if h))

by_src = {}
for w, s in zip(wavs, scores):
    by_src.setdefault(src_of(w), []).append(s)
print("\nper source (median score, clips):")
for k, v in sorted(by_src.items(), key=lambda kv: np.median(kv[1])):
    print(f"  {k:26} {np.median(v):.2f}  {len(v)}")

if apply_thr is not None:
    rej = base / "rejected"
    rej.mkdir(exist_ok=True)
    keep_names = set()
    for w, s in zip(wavs, scores):
        if s >= apply_thr:
            keep_names.add(w.stem)
        else:
            shutil.move(str(w), rej / w.name)
    meta = base / "metadata.csv"
    rows = [r for r in csv.reader(open(meta), delimiter="|") if r and r[0] in keep_names]
    shutil.copy(meta, base / "metadata_before_rescore.csv")
    with open(meta, "w", newline="") as f:
        csv.writer(f, delimiter="|").writerows(rows)
    print(f"\napplied >= {apply_thr}: kept {len(rows)} clips, rejected {len(wavs) - len(keep_names)} -> {rej}")
