import json

import numpy as np
import soundfile as sf

from clean_dataset import clean_manifest, keep_clip, source_of, split_by_source

E1, E2 = np.eye(4)[0], np.eye(4)[1]


def test_drops_clips_below_voice_threshold():
    embs = [E1] * 8 + [E2] * 2
    kept = [i for i, e in enumerate(embs) if keep_clip(duration=5.0, text="one two three four", voice_match=float(e @ E1), threshold=0.6)]
    assert kept == list(range(8))


def test_drops_too_short_and_too_long():
    ok = dict(text="one two three four", voice_match=0.9, threshold=0.6)
    assert not keep_clip(duration=1.9, **ok)
    assert not keep_clip(duration=15.1, **ok)
    assert keep_clip(duration=2.0, **ok)
    assert not keep_clip(duration=5.0, text="two words", voice_match=0.9, threshold=0.6)


def test_source_of_uses_file_index_or_block():
    assert source_of("rogan_40012") == "rogan_src4"
    assert source_of("morgan_00150", sequential=True) == "morgan_blk1"


def test_split_keeps_each_episode_on_one_side():
    rows = [{"source": f"s{i % 7}", "audio": f"a{i}"} for i in range(200)]
    train, held = split_by_source(rows, holdout_frac=0.02)
    assert {r["source"] for r in train}.isdisjoint({r["source"] for r in held})
    assert len(held) >= 4 and len(train) + len(held) == 200


def test_manifest_lines_have_required_keys(tmp_path):
    wavs = tmp_path / "wavs"
    wavs.mkdir()
    lines = []
    for i in range(6):
        sf.write(wavs / f"rogan_{i * 10000:05d}.wav", np.zeros(16000 * 3, dtype="float32"), 16000)
        lines.append(f"rogan_{i * 10000:05d}|one two three four|one two three four")
    (tmp_path / "metadata.csv").write_text("\n".join(lines))
    stats = clean_manifest("rogan", str(wavs), str(tmp_path / "metadata.csv"), str(tmp_path / "out"),
                           threshold=0.6, embed_fn=lambda p: E1)
    rows = [json.loads(l) for f in ("train.jsonl", "heldout.jsonl") for l in open(tmp_path / "out" / f)]
    assert len(rows) == 6 and stats["kept"] == 6
    for r in rows:
        assert set(r) >= {"audio", "text", "duration", "source"}
        assert r["audio"].startswith("/")
