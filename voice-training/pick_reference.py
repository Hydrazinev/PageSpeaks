"""Pick a voice's reference clip: high voice match, exact transcript, edges on pauses.

Usage: python pick_reference.py <voice>
Reads ../eval-runs/data/<voice>/train.jsonl, writes reference_clips/ref_<voice>_v2.wav and
updates reference_clips/references.json.
"""
import json
import os
import sys

import numpy as np

SILENCE_DBFS = -40.0
MARGIN_S = 0.1
MAX_WER = 0.05


def trim_to_pauses(audio: np.ndarray, sr: int) -> np.ndarray:
    frame = int(0.02 * sr)
    n = len(audio) // frame
    if n == 0:
        return audio
    rms = np.sqrt((audio[: n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
    loud = np.nonzero(20 * np.log10(rms) > SILENCE_DBFS)[0]
    if len(loud) == 0:
        return audio
    margin = int(MARGIN_S * sr)
    start = max(0, loud[0] * frame - margin)
    end = min(len(audio), (loud[-1] + 1) * frame + margin)
    return audio[start:end]


def pick_reference(train_jsonl, out_wav, min_s=8.0, max_s=12.0, top_k=20, transcribe_fn=None):
    import soundfile as sf
    from voice_eval import word_error_rate

    if transcribe_fn is None:
        from voice_eval import transcribe
        transcribe_fn = lambda p: transcribe(p)["text"]
    rows = [json.loads(l) for l in open(train_jsonl, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if min_s <= r["duration"] <= max_s]
    rows.sort(key=lambda r: r["voice_match"], reverse=True)
    for r in rows[:top_k]:
        audio, sr = sf.read(r["audio"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(1)
        sf.write(out_wav, trim_to_pauses(audio, sr), sr)
        text = transcribe_fn(out_wav).strip()
        if word_error_rate(r["text"], text) <= MAX_WER:
            return {"audio": out_wav, "text": text, "voice_match": r["voice_match"], "source_clip": r["audio"]}
    raise RuntimeError(f"no clip in the top {top_k} had a transcript matching its manifest text")


if __name__ == "__main__":
    voice = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    ref = pick_reference(f"{here}/../eval-runs/data/{voice}/train.jsonl", f"{here}/reference_clips/ref_{voice}_v2.wav")
    index = f"{here}/reference_clips/references.json"
    refs = json.load(open(index)) if os.path.exists(index) else {}
    refs[voice] = {**ref, "audio": os.path.basename(ref["audio"]), "source_clip": os.path.basename(ref["source_clip"])}
    json.dump(refs, open(index, "w"), indent=2)
    print(json.dumps(refs[voice], indent=2))
