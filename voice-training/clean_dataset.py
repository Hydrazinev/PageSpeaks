"""Build ECAPA-filtered VoxCPM2 training manifests with whole-source holdout.

Usage: python clean_dataset.py <voice> [threshold] [--sequential]
Reads dataset/<voice>/wavs + metadata.csv, writes ../eval-runs/data/<voice>/{train,heldout}.jsonl.
"""
import json
import os
import random
import sys

import numpy as np

MIN_S, MAX_S, MIN_WORDS = 2.0, 15.0, 3


def keep_clip(duration: float, text: str, voice_match: float, threshold: float) -> bool:
    return MIN_S <= duration <= MAX_S and len(text.split()) >= MIN_WORDS and voice_match >= threshold


def source_of(clip_id: str, sequential: bool = False) -> str:
    slug, num = clip_id.rsplit("_", 1)
    if sequential:  # older datasets numbered clips 0..N in recording order
        return f"{slug}_blk{int(num) // 100}"
    return f"{slug}_src{int(num) // 10000}"  # 1_prepare_voice.py: file_index * 10000 + n


def split_by_source(rows: list[dict], holdout_frac: float = 0.02, seed: int = 0) -> tuple[list[dict], list[dict]]:
    sources = sorted({r["source"] for r in rows})
    random.Random(seed).shuffle(sources)
    held_sources, held_count = set(), 0
    for s in sources:
        if held_count >= holdout_frac * len(rows):
            break
        held_sources.add(s)
        held_count += sum(r["source"] == s for r in rows)
    if len(held_sources) == len(sources) and len(sources) > 1:  # never hold out everything
        held_sources.discard(sources[-1])
    return [r for r in rows if r["source"] not in held_sources], [r for r in rows if r["source"] in held_sources]


def _read_metadata(path: str) -> dict[str, str]:
    out = {}
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("|")
        if len(parts) >= 2 and parts[0] and parts[0] != "audio_file":
            out[parts[0]] = parts[1]
    return out


def clean_manifest(voice, wav_dir, metadata, out_dir, threshold=0.60, holdout_frac=0.02,
                   sequential=False, embed_fn=None):
    import soundfile as sf
    from voice_eval import embed, voice_centroid

    embed_fn = embed_fn or embed
    texts = _read_metadata(metadata)
    ids = sorted(i for i in texts if os.path.exists(os.path.join(wav_dir, f"{i}.wav")))
    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(out_dir, "embeddings.npy")
    if embed_fn is embed and os.path.exists(cache):
        embs = np.load(cache)
    else:
        embs = np.stack([embed_fn(os.path.join(wav_dir, f"{i}.wav")) for i in ids])
        if embed_fn is embed:
            np.save(cache, embs)
    centroid, _ = voice_centroid(embs)
    rows = []
    for i, e in zip(ids, embs):
        path = os.path.abspath(os.path.join(wav_dir, f"{i}.wav"))
        info = sf.info(path)
        match = float(e @ centroid)
        if keep_clip(info.duration, texts[i], match, threshold):
            rows.append({"audio": path, "text": texts[i], "duration": round(info.duration, 3),
                         "source": source_of(i, sequential), "voice_match": round(match, 4)})
    train, held = split_by_source(rows, holdout_frac)
    for name, part in (("train.jsonl", train), ("heldout.jsonl", held)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in part)
    np.save(os.path.join(out_dir, "centroid.npy"), centroid)
    hours = lambda part: round(sum(r["duration"] for r in part) / 3600, 2)
    return {"total": len(ids), "kept": len(rows), "train": len(train), "heldout": len(held),
            "train_hours": hours(train), "heldout_hours": hours(held)}


if __name__ == "__main__":
    v = sys.argv[1]
    th = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 0.60
    here = os.path.dirname(os.path.abspath(__file__))
    stats = clean_manifest(v, f"{here}/dataset/{v}/wavs", f"{here}/dataset/{v}/metadata.csv",
                           f"{here}/../eval-runs/data/{v}", th, sequential="--sequential" in sys.argv)
    print(json.dumps(stats))
