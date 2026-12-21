"""
Find a clean reference clip of a podcast HOST without listening to hours of audio.

Idea: the host is the only voice present in every episode. Embed short windows
from two episodes with different guests (resemblyzer); windows whose best match
in the *other* episode is very high are the host. Average those → host embedding.
Then scan for sustained host-only stretches and export the best few as
reference-clip candidates (with Whisper transcripts) for a human to pick.

Usage:
  python find_host_ref.py <slug> <ep_a.mp3> <ep_b.mp3> [--scan more.mp3 ...]
Outputs:
  reference_clips/<slug>_embedding.npy
  reference_clips/<slug>_cand_<n>.wav  (+ printed transcript + similarity)
"""

import sys
from pathlib import Path

import numpy as np
from pydub import AudioSegment
from resemblyzer import VoiceEncoder, preprocess_wav

WIN_S = 6          # window length for embedding
HOP_S = 20         # sample a window every HOP_S seconds
SKIP_S = 300       # skip intro / pre-roll ads
REF_LEN_S = 24     # target reference clip length
OUT = Path(__file__).parent / "reference_clips"


def load(path: Path) -> AudioSegment:
    return AudioSegment.from_mp3(path).set_channels(1).set_frame_rate(16000)


def to_np(seg: AudioSegment) -> np.ndarray:
    return np.array(seg.get_array_of_samples()).astype(np.float32) / 32768.0


def embed_windows(enc, audio: AudioSegment, hop_s=HOP_S):
    starts, embs = [], []
    for s in range(SKIP_S, int(audio.duration_seconds) - WIN_S, hop_s):
        w = preprocess_wav(to_np(audio[s * 1000:(s + WIN_S) * 1000]), source_sr=16000)
        if len(w) < 16000 * 3:          # mostly silence
            continue
        starts.append(s)
        embs.append(enc.embed_utterance(w))
    return np.array(starts), np.array(embs)


def main():
    slug, ep_a, ep_b = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    scan = [Path(p) for p in sys.argv[sys.argv.index("--scan") + 1:]] if "--scan" in sys.argv else []

    enc = VoiceEncoder("cpu")
    a, b = load(ep_a), load(ep_b)
    sa, ea = embed_windows(enc, a)
    sb, eb = embed_windows(enc, b)
    print(f"windows: {len(ea)} in A, {len(eb)} in B")

    cross = ea @ eb.T
    best_a, best_b = cross.max(1), cross.max(0)
    # host windows = top quartile of cross-episode agreement
    host = np.vstack([ea[best_a >= np.quantile(best_a, 0.75)], eb[best_b >= np.quantile(best_b, 0.75)]])
    host_emb = host.mean(0)
    host_emb /= np.linalg.norm(host_emb)
    OUT.mkdir(exist_ok=True)
    np.save(OUT / f"{slug}_embedding.npy", host_emb)

    sim_a = ea @ host_emb
    print(f"host similarity in A: median={np.median(sim_a):.2f}  "
          f"host-like(>=0.80)={np.mean(sim_a >= 0.80):.0%} of windows")

    # Scan for sustained host-only stretches (every 4s sub-window must match)
    cands = []
    for ep in [ep_a, ep_b, *scan]:
        audio = a if ep == ep_a else b if ep == ep_b else load(ep)
        for s in range(SKIP_S, int(audio.duration_seconds) - REF_LEN_S, 30):
            subs = [preprocess_wav(to_np(audio[(s + k) * 1000:(s + k + 4) * 1000]), source_sr=16000)
                    for k in range(0, REF_LEN_S, 4)]
            if any(len(w) < 16000 * 2.5 for w in subs):   # gaps / silence
                continue
            sims = [float(enc.embed_utterance(w) @ host_emb) for w in subs]
            if min(sims) >= 0.82:
                cands.append((min(sims), ep, s))
    cands.sort(reverse=True)
    print(f"{len(cands)} sustained host-only stretches found")

    import mlx_whisper
    for n, (score, ep, s) in enumerate(cands[:5], 1):
        clip = AudioSegment.from_mp3(ep)[s * 1000:(s + REF_LEN_S) * 1000].set_channels(1).set_frame_rate(24000)
        path = OUT / f"{slug}_cand_{n}.wav"
        clip.export(path, format="wav")
        text = mlx_whisper.transcribe(str(path), path_or_hf_repo="mlx-community/whisper-medium-mlx",
                                      language="en")["text"].strip()
        print(f"\n[{n}] {path.name}  min-sim={score:.2f}  ({ep.name} @ {s // 60}:{s % 60:02d})\n    {text}")


if __name__ == "__main__":
    main()
