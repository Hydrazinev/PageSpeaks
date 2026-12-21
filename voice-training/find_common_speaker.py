"""
Find the voice fingerprint of a recurring GUEST (or host) across many recordings.

find_host_ref.py compares two episodes, which breaks down when both are full of
similar voices (e.g. three male podcast hosts + a male guest): too many windows
"match". Here we use N recordings with *different* other speakers. A window is the
target only if it has a close match in (almost) every other recording; interviewers
appear in one recording only, so they drop out. The surviving windows are averaged,
then refined once against all windows.

Usage:
  python find_common_speaker.py <slug> <rec1.mp3> <rec2.mp3> ... (5+ recommended)
Outputs:
  reference_clips/<slug>_embedding.npy
"""

import sys
from pathlib import Path

import numpy as np
from pydub import AudioSegment
from resemblyzer import VoiceEncoder, preprocess_wav

WIN_S = 6
HOP_S = 15
MATCH = 0.80       # cosine similarity counted as "same voice"
REFINE = 0.82      # after the first estimate, keep windows this close to it


def windows(path):
    audio = AudioSegment.from_file(path).set_channels(1).set_frame_rate(16000)
    x = np.array(audio.get_array_of_samples()).astype(np.float32) / 32768.0
    out = []
    for start in range(0, int(len(x) / 16000) - WIN_S, HOP_S):
        seg = x[start * 16000:(start + WIN_S) * 16000]
        if np.sqrt((seg ** 2).mean()) > 0.01:   # skip near-silence
            out.append(seg)
    return out


def main():
    slug, files = sys.argv[1], sys.argv[2:]
    assert len(files) >= 3, "need at least 3 recordings with different other speakers"
    enc = VoiceEncoder()
    embs = []
    for f in files:
        w = [enc.embed_utterance(preprocess_wav(s, source_sr=16000)) for s in windows(f)]
        embs.append(np.array(w))
        print(f"{Path(f).name}: {len(w)} windows", flush=True)

    n = len(files)
    need = n - 1 if n <= 4 else n - 2           # allow one or two recordings to miss
    keep = []
    for i, E in enumerate(embs):
        others = [embs[j] for j in range(n) if j != i]
        for e in E:
            hits = sum((O @ e).max() >= MATCH for O in others)
            if hits >= need:
                keep.append(e)
    print(f"windows matching in >= {need}/{n - 1} other recordings: {len(keep)}", flush=True)
    assert keep, "no common voice found — use recordings with more distinct other speakers"

    ref = np.mean(keep, axis=0); ref /= np.linalg.norm(ref)
    allw = np.concatenate(embs)
    sims = allw @ ref
    refined = allw[sims >= REFINE]
    ref = refined.mean(axis=0); ref /= np.linalg.norm(ref)
    sims = allw @ ref
    print(f"refined on {len(refined)} windows; share of all windows >= {REFINE}: "
          f"{(sims >= REFINE).mean() * 100:.0f}%", flush=True)
    for f, E in zip(files, embs):
        s = E @ ref
        print(f"  {Path(f).name:24} target-voice share {(s >= REFINE).mean() * 100:4.0f}%  median sim {np.median(s):.2f}")

    out = Path(__file__).parent / "reference_clips" / f"{slug}_embedding.npy"
    np.save(out, ref)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
