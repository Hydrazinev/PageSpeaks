"""Shared scoring for voice experiments: voice match (ECAPA), clarity and word errors (Whisper).

Voice match is the cosine similarity between a clip's ECAPA speaker embedding and a
centroid built from real recordings of the person that no model was given.
"""
import os
import re

import numpy as np

WHISPER_REPO = "mlx-community/whisper-large-v3-turbo"
_encoder = None


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = _words(reference), _words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    row = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, row[0] = row[0], i
        for j in range(1, len(hyp) + 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
    return row[len(hyp)] / len(ref)


def _normalise(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def voice_centroid(embeddings: np.ndarray, keep_above: float = 0.5) -> tuple[np.ndarray, int]:
    first = _normalise(embeddings.mean(0))
    mask = embeddings @ first > keep_above
    kept = embeddings[mask] if mask.sum() >= 5 else embeddings
    return _normalise(kept.mean(0)), len(kept)


def embed(path: str) -> np.ndarray:
    global _encoder
    import soundfile as sf
    import torch
    import torchaudio
    from speechbrain.inference.speaker import EncoderClassifier

    if _encoder is None:
        _encoder = EncoderClassifier.from_hparams(
            "speechbrain/spkrec-ecapa-voxceleb", savedir=os.path.expanduser("~/.cache/ecapa")
        )
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(1)
    wav = torchaudio.functional.resample(torch.from_numpy(audio)[None], sr, 16000)
    return _normalise(_encoder.encode_batch(wav).squeeze().detach().cpu().numpy())


def transcribe(path: str) -> dict:
    import mlx_whisper

    return mlx_whisper.transcribe(path, path_or_hf_repo=WHISPER_REPO, word_timestamps=True, language="en")


def score_clip(path: str, text: str, centroid: np.ndarray) -> dict:
    result = transcribe(path)
    probs = [w["probability"] for s in result["segments"] for w in s.get("words", [])]
    return {
        "voice_match": float(embed(path) @ centroid),
        "clarity": float(np.mean(probs)) if probs else 0.0,
        "wer": word_error_rate(text, result["text"]),
        "transcript": result["text"].strip(),
    }


def score_run(run_dir: str, voice: str, system: str, texts: list[str], centroid: np.ndarray) -> list[dict]:
    rows = []
    for n, text in enumerate(texts, 1):
        path = os.path.join(run_dir, f"{voice}_{n}_{system}.wav")
        if os.path.exists(path):
            rows.append({"voice": voice, "system": system, "n": n, **score_clip(path, text, centroid)})
    return rows
