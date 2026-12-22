import json

import numpy as np
import soundfile as sf

from pick_reference import pick_reference

SR = 16000


def _clip(path, seconds, lead=0.5, tail=0.5):
    tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(SR * seconds)) / SR)
    sil = lambda s: np.zeros(int(SR * s))
    sf.write(path, np.concatenate([sil(lead), tone, sil(tail)]).astype("float32"), SR)


def _manifest(tmp_path, clips):
    lines = []
    for name, secs, text, match in clips:
        p = tmp_path / f"{name}.wav"
        _clip(p, secs)
        lines.append(json.dumps({"audio": str(p), "text": text, "duration": secs + 1.0, "voice_match": match}))
    m = tmp_path / "train.jsonl"
    m.write_text("\n".join(lines))
    return str(m)


def test_reference_text_is_transcript_of_window(tmp_path):
    seen = []
    def fake_transcribe(path):
        seen.append(path)
        return "words spoken in the trimmed window"
    m = _manifest(tmp_path, [("a", 9.0, "words spoken in the trimmed window", 0.9)])
    out = str(tmp_path / "ref.wav")
    ref = pick_reference(m, out, transcribe_fn=fake_transcribe)
    assert seen[-1] == out
    assert ref["text"] == "words spoken in the trimmed window"
    assert sf.info(out).duration < 10.0  # silent edges were trimmed


def test_rejects_clip_whose_transcript_disagrees(tmp_path):
    m = _manifest(tmp_path, [("bad", 9.0, "the manifest says this", 0.95), ("good", 9.0, "this one matches", 0.80)])
    texts = {"bad": "something completely different here", "good": "this one matches"}
    def fake_transcribe(path):
        return texts["bad"] if "bad" in path else texts["good"]
    ref = pick_reference(m, str(tmp_path / "ref.wav"), transcribe_fn=fake_transcribe)
    assert ref["text"] == "this one matches"
    assert ref["source_clip"].endswith("good.wav")


def test_respects_length_bounds(tmp_path):
    m = _manifest(tmp_path, [("short", 4.0, "too short clip text", 0.99), ("ok", 9.0, "right length clip", 0.7)])
    ref = pick_reference(m, str(tmp_path / "ref.wav"), transcribe_fn=lambda p: "right length clip")
    assert ref["source_clip"].endswith("ok.wav")
