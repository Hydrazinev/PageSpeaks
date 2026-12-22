import numpy as np

from speaking_style import pause_stats, pitch_range_semitones, speaking_rate

SR = 16000


def _tone(seconds, hz=150.0):
    t = np.arange(int(SR * seconds)) / SR
    return (0.3 * np.sin(2 * np.pi * hz * t)).astype("float32")


def _sil(seconds):
    return np.zeros(int(SR * seconds), dtype="float32")


def test_speaking_rate_ignores_edge_silence():
    audio = np.concatenate([_sil(1.0), _tone(2.0), _sil(1.0)])
    assert abs(speaking_rate("one two three four five six", audio, SR) - 3.0) < 0.1


def test_pause_stats_counts_only_long_gaps():
    audio = np.concatenate([_tone(1), _sil(0.5), _tone(1), _sil(0.05), _tone(1)])
    count, mean_s = pause_stats(audio, SR)
    assert count == 1
    assert abs(mean_s - 0.5) < 0.06


def test_pitch_range_flat_tone_is_near_zero_and_sweep_is_wide():
    flat = _tone(2.0, 150.0)
    t = np.arange(int(SR * 2.0)) / SR
    sweep = (0.3 * np.sin(2 * np.pi * (100 * t + 50 * t ** 2))).astype("float32")  # 100 -> 300 Hz
    assert pitch_range_semitones(flat, SR) < 1.0
    assert pitch_range_semitones(sweep, SR) > 10.0
