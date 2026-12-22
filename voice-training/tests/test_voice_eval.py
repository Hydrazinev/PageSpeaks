import numpy as np
from voice_eval import word_error_rate, voice_centroid


def test_wer_identical_is_zero():
    assert word_error_rate("Hello, world.", "hello world") == 0.0


def test_wer_one_dropped_word():
    assert word_error_rate("a b c d", "a b d") == 0.25


def _unit(v):
    return v / np.linalg.norm(v)


def test_centroid_drops_outlier():
    rng = np.random.default_rng(0)
    e1 = np.eye(8)[0]
    rows = [_unit(e1 + 0.05 * rng.standard_normal(8)) for _ in range(9)] + [np.eye(8)[1]]
    c, kept = voice_centroid(np.stack(rows))
    assert kept == 9
    assert c @ e1 > 0.99


def test_centroid_keeps_all_when_too_few_survive():
    rows = np.stack([np.eye(8)[i] for i in range(4)])
    c, kept = voice_centroid(rows)
    assert kept == 4
    assert abs(np.linalg.norm(c) - 1) < 1e-6
