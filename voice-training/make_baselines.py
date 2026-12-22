"""Frozen baselines. Usage: python make_baselines.py live <voice> | score <voice>"""
import json, os, sys, urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "eval-runs", "baseline")
API = "https://hydrazinev--osho-tts-oshotts-web.modal.run/synthesize"
TEXTS = [l.strip() for l in open(os.path.join(HERE, "eval_texts.txt"), encoding="utf-8") if l.strip()]
SYSTEMS = ("live", "omnivoice", "voxcpm2", "qwen3")


def make_live(voice: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    for n, text in enumerate(TEXTS, 1):
        req = urllib.request.Request(API, data=json.dumps({"text": text, "speed": 1.0, "speaker": voice}).encode(),
                                     headers={"Content-Type": "application/json"})
        data = urllib.request.urlopen(req, timeout=300).read()
        open(os.path.join(OUT, f"{voice}_{n}_live.wav"), "wb").write(data)
        print(voice, n, len(data), "bytes", flush=True)


def score(voice: str, run_dir: str = OUT, systems=SYSTEMS) -> list[dict]:
    from voice_eval import score_run
    centroid = np.load(os.path.join(HERE, "..", "eval-runs", "data", voice, "centroid.npy"))
    from speaking_style import style_of
    rows = [r for s in systems for r in score_run(run_dir, voice, s, TEXTS, centroid)]
    for r in rows:
        r.update(style_of(os.path.join(run_dir, f"{voice}_{r['n']}_{r['system']}.wav"), TEXTS[r["n"] - 1]))
    held = [json.loads(l) for l in open(os.path.join(HERE, "..", "eval-runs", "data", voice, "heldout.jsonl"))][:30]
    real = [style_of(h["audio"], h["text"]) for h in held]
    rows.append({"voice": voice, "system": "real", **{k: float(np.mean([x[k] for x in real])) for k in real[0]}})
    path = os.path.join(run_dir, f"scores_{voice}.json")
    json.dump(rows, open(path, "w"), indent=1)
    for s in systems:
        xs = [r for r in rows if r["system"] == s]
        if xs:
            print(f"{voice:8}{s:10} n={len(xs)} voice_match={np.mean([r['voice_match'] for r in xs]):.3f} "
                  f"clarity={np.mean([r['clarity'] for r in xs]):.3f} wer={np.mean([r['wer'] for r in xs])*100:.1f}% "
                  f"rate={np.mean([r['rate_wps'] for r in xs]):.2f}w/s pitch={np.mean([r['pitch_range_st'] for r in xs]):.1f}st "
                  f"pause={np.mean([r['mean_pause_s'] for r in xs]):.2f}s")
    real = rows[-1]
    print(f"{voice:8}{'REAL':10} rate={real['rate_wps']:.2f}w/s pitch={real['pitch_range_st']:.1f}st pause={real['mean_pause_s']:.2f}s")
    return rows


def score_same(voice: str, run_dir: str = OUT) -> list[dict]:
    """Score every system saying the exact words real Joe said (eval_texts_real_<voice>.json)."""
    from voice_eval import score_clip
    from speaking_style import style_of
    centroid = np.load(os.path.join(HERE, "..", "eval-runs", "data", voice, "centroid.npy"))
    items = json.load(open(os.path.join(HERE, f"eval_texts_real_{voice}.json")))
    rows = []
    for n, it in enumerate(items, 1):
        rows.append({"system": "real", "n": n, **score_clip(os.path.join(HERE, it["audio"]), it["text"], centroid), **style_of(os.path.join(HERE, it["audio"]), it["text"])})
        for s in SYSTEMS:
            f = os.path.join(run_dir, f"{voice}_r{n}_{s}.wav")
            if os.path.exists(f):
                rows.append({"system": s, "n": n, **score_clip(f, it["text"], centroid), **style_of(f, it["text"])})
    json.dump(rows, open(os.path.join(run_dir, f"scores_same_{voice}.json"), "w"), indent=1)
    for s in ("real",) + SYSTEMS:
        rs = [r for r in rows if r["system"] == s]
        if rs:
            print(f"{s:10} match {np.mean([r['voice_match'] for r in rs]):.3f}  errors {np.mean([r['wer'] for r in rs]) * 100:4.1f}%  "
                  f"{np.mean([r['rate_wps'] for r in rs]):.2f} w/s  pitch {np.mean([r['pitch_range_st'] for r in rs]):.1f} st")
    return rows


if __name__ == "__main__":
    {"live": make_live, "score": score, "score_same": score_same}[sys.argv[1]](sys.argv[2])
