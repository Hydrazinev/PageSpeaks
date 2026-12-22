"""How someone talks, as numbers: speaking rate, pauses and pitch range.

Compare a model's clips with held-out real clips of the same person; closer is better.
"""
import numpy as np

SILENCE_DBFS = -40.0
FRAME_S = 0.02
MIN_PAUSE_S = 0.15


def _loud_frames(audio: np.ndarray, sr: int) -> np.ndarray:
    frame = int(FRAME_S * sr)
    n = len(audio) // frame
    rms = np.sqrt((audio[: n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(rms) > SILENCE_DBFS


def speaking_rate(text: str, audio: np.ndarray, sr: int) -> float:
    """Words per second over the span from the first to the last sound."""
    loud = np.nonzero(_loud_frames(audio, sr))[0]
    if len(loud) == 0:
        return 0.0
    span = (loud[-1] - loud[0] + 1) * FRAME_S
    return len(text.split()) / span


def pause_stats(audio: np.ndarray, sr: int) -> tuple[int, float]:
    """Number of inner silent gaps of at least MIN_PAUSE_S, and their mean length in seconds."""
    loud = _loud_frames(audio, sr)
    idx = np.nonzero(loud)[0]
    if len(idx) == 0:
        return 0, 0.0
    inner = ~loud[idx[0] : idx[-1] + 1]
    gaps, run = [], 0
    for quiet in inner:
        if quiet:
            run += 1
        elif run:
            gaps.append(run * FRAME_S)
            run = 0
    gaps = [g for g in gaps if g >= MIN_PAUSE_S]
    return len(gaps), float(np.mean(gaps)) if gaps else 0.0


def pitch_range_semitones(audio: np.ndarray, sr: int) -> float:
    """Spread of the voice's pitch: 5th to 95th percentile of voiced f0, in semitones."""
    import librosa

    f0, voiced, _ = librosa.pyin(audio, fmin=60, fmax=400, sr=sr, frame_length=1024)
    f0 = f0[voiced & ~np.isnan(f0)]
    if len(f0) < 10:
        return 0.0
    lo, hi = np.percentile(f0, [5, 95])
    return float(12 * np.log2(hi / lo))


def style_of(path: str, text: str) -> dict:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(1)
    count, mean_pause = pause_stats(audio, sr)
    return {"rate_wps": speaking_rate(text, audio, sr), "pauses": count, "mean_pause_s": mean_pause,
            "pitch_range_st": pitch_range_semitones(audio, sr)}
