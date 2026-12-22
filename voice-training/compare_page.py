"""Build eval-runs/compare/index.html: real voice + every system, same sentences, with scores.

Usage: python compare_page.py <voice> [extra_system_dir ...]
Serve with: python -m http.server 8765 --directory ../eval-runs
"""
import html
import json
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "eval-runs")
TEXTS = [l.strip() for l in open(os.path.join(HERE, "eval_texts.txt"), encoding="utf-8") if l.strip()]
LABELS = {"live": "Our current model (F5-TTS, live site)", "omnivoice": "OmniVoice (untrained)",
          "voxcpm2": "VoxCPM2 (untrained)", "qwen3": "Qwen3-TTS 1.7B (untrained)"}


def build(voice: str) -> str:
    out = os.path.join(RUNS, "compare")
    os.makedirs(out, exist_ok=True)
    scores_path = os.path.join(RUNS, "baseline", f"scores_{voice}.json")
    scores = json.load(open(scores_path)) if os.path.exists(scores_path) else []
    by = {(r["system"], r.get("n")): r for r in scores}
    systems = [s for s in LABELS if os.path.exists(os.path.join(RUNS, "baseline", f"{voice}_1_{s}.wav"))]

    real = [json.loads(l) for l in open(os.path.join(RUNS, "data", voice, "heldout.jsonl"))]
    random.Random(0).shuffle(real)
    real_html = ""
    for r in real[:4]:
        name = "real_" + os.path.basename(r["audio"])
        shutil.copy(r["audio"], os.path.join(out, name))
        real_html += f"<div class=real><audio controls preload=none src='{name}'></audio><span>{html.escape(r['text'][:120])}</span></div>"

    def summary(s):
        xs = [r for r in scores if r["system"] == s and "voice_match" in r]
        if not xs:
            return ""
        m = lambda k: sum(r[k] for r in xs) / len(xs)
        return (f"<div class=sum>voice match <b>{m('voice_match'):.3f}</b> · clarity {m('clarity'):.3f} · "
                f"word errors {m('wer') * 100:.1f}% · {m('rate_wps'):.2f} words/s · pitch range {m('pitch_range_st'):.1f} st</div>")

    realrow = by.get(("real", None))
    real_sum = (f"<p class=sum>Real Joe, held-out episode: {realrow['rate_wps']:.2f} words/s · pitch range "
                f"{realrow['pitch_range_st']:.1f} st · mean pause {realrow['mean_pause_s']:.2f} s</p>" if realrow else "")
    head = "".join(f"<th>{LABELS[s]}{summary(s)}</th>" for s in systems)
    rows = ""
    for n, text in enumerate(TEXTS, 1):
        cells = ""
        for s in systems:
            src = f"{voice}_{n}_{s}.wav"
            shutil.copy(os.path.join(RUNS, "baseline", src), os.path.join(out, src))
            r = by.get((s, n))
            note = f"<div class=note>match {r['voice_match']:.2f} · errors {r['wer'] * 100:.0f}%</div>" if r else ""
            cells += f"<td><audio controls preload=none src='{src}'></audio>{note}</td>"
        rows += f"<tr><td class=t>{html.escape(text)}</td>{cells}</tr>"

    same_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"eval_texts_real_{voice}.json")
    same_html = ""
    if os.path.exists(same_path):
        ss_path = os.path.join(RUNS, "baseline", f"scores_same_{voice}.json")
        ss = {(r["system"], r["n"]): r for r in json.load(open(ss_path))} if os.path.exists(ss_path) else {}
        same_sys = [s for s in LABELS if os.path.exists(os.path.join(RUNS, "baseline", f"{voice}_r1_{s}.wav"))]
        srows = ""
        for n, item in enumerate(json.load(open(same_path)), 1):
            rname = f"same_real_{n}.wav"
            shutil.copy(os.path.join(HERE, item["audio"]), os.path.join(out, rname))
            rr = ss.get(("real", n))
            rnote = f"<div class=note>{rr['rate_wps']:.2f} words/s</div>" if rr else ""
            cells = f"<td class=realcell><audio controls preload=none src='{rname}'></audio>{rnote}</td>"
            for s in same_sys:
                src = f"{voice}_r{n}_{s}.wav"
                shutil.copy(os.path.join(RUNS, "baseline", src), os.path.join(out, src))
                r = ss.get((s, n))
                note = (f"<div class=note>match {r['voice_match']:.2f} · errors {r['wer'] * 100:.0f}% · {r['rate_wps']:.2f} words/s</div>" if r else "")
                cells += f"<td><audio controls preload=none src='{src}'></audio>{note}</td>"
            srows += f"<tr><td class=t>{html.escape(item['text'])}</td>{cells}</tr>"
        shead = "<th>Real Joe (original)</th>" + "".join(f"<th>{LABELS[s]}</th>" for s in same_sys)
        same_html = (f"<h2>Same words as real Joe</h2><p>Each row: what Joe actually said in an episode no model trained on, "
                     f"then every model saying exactly the same words.</p><table><tr><th>Sentence</th>{shead}</tr>{srows}</table>")

    page = f"""<!DOCTYPE html><meta charset=utf-8><title>Joe Rogan: real vs models</title>
<style>body{{font:14px -apple-system,sans-serif;margin:28px;color:#1d1d1f}}h1{{font-size:22px}}
table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #e3e3e3;padding:8px;vertical-align:top;text-align:left}}
th{{font-weight:600;font-size:13px}}td.t{{width:22%;color:#444}}audio{{width:100%;min-width:180px}}
.sum{{font-weight:400;color:#555;font-size:12px;margin-top:4px}}.note{{color:#777;font-size:12px}}
.real{{display:flex;gap:12px;align-items:center;margin:6px 0}}.real audio{{width:320px}}.real span{{color:#555}}.realcell{{background:#fff6e0}}</style>
<h1>Joe Rogan — the real voice against every model</h1>
{same_html}<h2>Real Joe (from an episode no model was trained on)</h2>{real_sum}{real_html}
<h2>Same 6 sentences, every model</h2>
<p>Voice match: how much it sounds like real Joe (his own reference clip scores 0.94). Higher is better.</p>
<table><tr><th>Sentence</th>{head}</tr>{rows}</table>"""
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(page)
    return os.path.join(out, "index.html")


if __name__ == "__main__":
    print(build(sys.argv[1]))
