"""
Parallel transcription for a prepared dataset (speeds up the slow STEP 3 of 1_prepare_voice.py).
Usage:
  python transcribe_parallel.py <slug> shard <i> <n>   # transcribe every n-th clip starting at i
  python transcribe_parallel.py <slug> merge            # merge shards → metadata.csv, drop <3-word clips
"""
import csv, sys
from pathlib import Path

SLUG = sys.argv[1]
DS = Path(__file__).parent / "dataset" / SLUG
WAVS = DS / "wavs"

if sys.argv[2] == "shard":
    import mlx_whisper
    i, n = int(sys.argv[3]), int(sys.argv[4])
    clips = sorted(WAVS.glob("*.wav"))[i::n]
    out = DS / f"meta_shard{i}.csv"
    done = {r[0] for r in csv.reader(open(out), delimiter="|")} if out.exists() else set()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="|")
        for k, p in enumerate(clips):
            if p.stem in done:
                continue
            text = mlx_whisper.transcribe(str(p), path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                                          language="en")["text"].strip()
            w.writerow([p.stem, text]); f.flush()
            if k % 200 == 0:
                print(f"shard {i}: {k}/{len(clips)}", flush=True)
    print(f"shard {i}: done", flush=True)
else:
    rows = {}
    for s in DS.glob("meta_shard*.csv"):
        rows.update({r[0]: r[1] for r in csv.reader(open(s, encoding="utf-8"), delimiter="|") if len(r) == 2})
    kept = 0
    with open(DS / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="|")
        for p in sorted(WAVS.glob("*.wav")):
            t = rows.get(p.stem, "")
            if len(t.split()) >= 3:
                w.writerow([p.stem, t, t]); kept += 1
            elif p.stem in rows:
                p.unlink()
    print(f"kept {kept} clips; missing transcripts: {sum(1 for p in WAVS.glob('*.wav') if p.stem not in rows)}")
