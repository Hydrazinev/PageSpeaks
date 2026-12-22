# PageSpeaks

> Paste any text. Hear it in your chosen voice — fine-tuned AI voice clones of multiple speakers.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-pagespeaks.vercel.app-black?style=for-the-badge&logo=vercel)](https://pagespeaks.vercel.app)
[![Model](https://img.shields.io/badge/Model-HuggingFace-orange?style=for-the-badge&logo=huggingface)](https://huggingface.co/Hydrazinenv/osho-tts-model)
[![GPU](https://img.shields.io/badge/Inference-Modal%20T4%20GPU-purple?style=for-the-badge)](https://modal.com)

## Voices

| Voice | Training data | Model |
| ----- | ------------- | ----- |
| **Osho** | 19 h of lectures · 6,676 clips | [Hydrazinenv/osho-tts-model](https://huggingface.co/Hydrazinenv/osho-tts-model) |
| **Morgan Freeman** | 5.5 h of narration · 1,573 clips | [Hydrazinenv/morgan-tts-model](https://huggingface.co/Hydrazinenv/morgan-tts-model) |
| **Joe Rogan** | 13.3 h from 18 podcast episodes · 5,147 clips | VoxCPM2 + our LoRA (step 500), served from a Modal Volume |

Osho and Morgan serve 1.35 GB EMA-only F5-TTS checkpoints (stripped from 5.4 GB training checkpoints, identical audio) and share one Modal T4 GPU, loading on first request. Joe Rogan runs on VoxCPM2 (2.3B) with a LoRA we fine-tuned, in its own Modal L4 container; if it fails, the server falls back to his earlier F5-TTS model.

---

## The Problem

I wanted to hear specific voices read any text — not a robot voice, not a close approximation, but something that actually captures their unique accent, cadence, and speech patterns. PageSpeaks brings literature to life by synthesizing text in the voices of multiple speakers.

**First attempt: zero-shot voice cloning.**
F5-TTS can clone a voice from a short reference clip at inference time — no training required. I fed it 10 seconds of Osho's audio as a reference and asked it to synthesize new text.

The result? _Close, but wrong._ The pitch and cadence were in the right ballpark. But the accent — the phoneme shapes, the vowel sounds, the stress patterns — those were completely off. It sounded like someone doing a rough impression, not the real thing.

**Why zero-shot fails at accent:**
A 10-second clip doesn't contain enough examples of every phoneme Osho produces. The model fills in the gaps with its training prior (mostly American/British English). Accent is deep — it's not just rhythm, it's how each individual sound is shaped, and that requires seeing hundreds of examples per sound across many different words and contexts.

**The fix: fine-tuning on 19 hours of real audio.**
Instead of asking the model to infer the accent at runtime, I trained it directly on Osho's voice — 6,676 clips covering thousands of unique words. After fine-tuning, the accent is baked into the model weights, not guessed from a clip.

---

## What PageSpeaks Does

A full end-to-end voice synthesis platform: raw audio → processed dataset → fine-tuned models → serverless GPU API → web interface for text-to-speech in multiple voices.

```
Raw Audio (multiple speakers, ~19h+ per voice)
         │
         ▼
 ┌─────────────────────┐
 │   Audio Pipeline    │  pydub · noisereduce · Whisper
 │   Segmentation      │  silence-split → denoise → transcribe
 └──────────┬──────────┘
            │
            ▼
 ┌─────────────────────┐
 │   F5-TTS Dataset    │  mel spectrograms · duration.json
 │   Per-Speaker       │  pinyin tokenizer · multi-voice
 └──────────┬──────────┘
            │
            ▼
 ┌─────────────────────┐
 │   Fine-tuning       │  F5TTS_v1_Base · multi-GPU training
 │   Per-Voice Model   │  flow-matching · voice-specific accent
 └──────────┬──────────┘
            │  Checkpoints → Hugging Face Hub
            ▼
 ┌─────────────────────┐
 │   Modal FastAPI     │  Serverless T4 GPU · multi-model cache
 │   /synthesize       │  nfe_step=32 · streams WAV chunks
 └──────────┬──────────┘
            │
            ▼
 ┌─────────────────────┐
 │   Next.js 16        │  Vercel · Tailwind · TypeScript
 │   Web App           │  voice switcher · chunk/stream/download
 └─────────────────────┘
```

---

## Engineering Decisions

### Zero-shot vs Fine-tuning

Zero-shot voice cloning is fast to set up but captures only surface-level voice characteristics. For accent — which lives in phoneme-level patterns learned over thousands of examples — fine-tuning is necessary. The 19-hour dataset gave the model enough coverage of Osho's phoneme inventory to reproduce his accent reliably.

### Why F5-TTS (flow-matching) over XTTS / Tortoise?

Flow-matching models converge faster and generalise better from single-speaker datasets. XTTS required more data for comparable quality; Tortoise was too slow for real-time inference. F5-TTS hit a good accent match by epoch 10.

### Audio pipeline design

Raw lecture recordings had background noise, applause, and inconsistent silence. The pipeline:

1. Splits on silence (min 400ms gap, -40dB threshold) to get natural sentence breaks
2. Merges short chunks up to 12 seconds (the model's sweet spot)
3. Denoises each clip with `noisereduce` using the first 300ms as a noise profile
4. Transcribes with Whisper `medium` — filters clips with fewer than 3 words

This produced 6,676 clean clips averaging ~10 seconds each.

### Isolating one voice from a podcast (Joe Rogan)

A podcast has two speakers talking over each other. `find_host_ref.py` builds a voice fingerprint (resemblyzer embedding) from what stays the same across episodes with *different* guests: the host. Every clip is then scored against it, and only clips above a strict 0.82 cosine similarity are kept, which dropped guests even when they sounded similar. 18 episodes (50 h raw) became 6,951 clips (18.7 h) of Joe alone.

### A stronger base model for Joe (VoxCPM2 + LoRA)

Untrained zero-shot models (OmniVoice, VoxCPM2, Qwen3-TTS) matched Joe's voice better than our fine-tuned F5-TTS, so we fine-tuned VoxCPM2 with LoRA (r=32, attention layers of the language model and diffusion transformer) on the data re-cleaned with an ECAPA speaker check: 5,147 clips, 13.3 h. Every checkpoint was scored on held-out sentences that real Joe said, with two independent voice-match metrics (ECAPA, Resemblyzer) plus Whisper word errors:

| System (same words as real Joe) | ECAPA match | Word errors |
| --- | --- | --- |
| Real Joe | 0.912 | – |
| OmniVoice, untrained (benchmark) | 0.901 | 0% |
| **VoxCPM2 + our LoRA, step 500** | **0.865–0.880** | **1.9%** |
| Previous F5-TTS model | 0.842 | 2.7% |

Training longer made the voice drift (step 1,991: 0.774), so the model stops at step 500. The sample clip it hears was chosen by generating the same sentences with 19 candidate clips and keeping the best. Output is slowed to 0.86× to match Joe's natural pace (VoxCPM2 speaks ~4.1 words/s; Joe ~3.45). OmniVoice is still ahead on voice match; it is kept only as a benchmark.

### Why Modal for inference?

Serverless GPU means zero idle cost. Each voice's checkpoint downloads from Hugging Face Hub on first run and is cached in a Modal Volume — subsequent cold starts take ~30s instead of ~3min. Multiple models fit on a single T4 GPU.

### Streaming playback

Rather than synthesizing the full text before playing, the frontend splits input into 800-character chunks at sentence boundaries and streams them sequentially. The user hears audio in ~3 seconds while the rest is being synthesized in the background.

Each chunk's audio blob is kept in memory during playback. When the session finishes, the **Download WAV** button merges all chunks into a single file using the Web Audio API — no re-synthesis needed.

**Keyboard shortcuts:** Space to play/pause, Esc to stop (disabled when focus is in the textarea).

---

## Tech Stack

| Layer             | Technology                         | Role                |
| ----------------- | ---------------------------------- | ------------------- |
| **Model**         | F5-TTS (flow-matching)             | Voice synthesis     |
| **Training**      | PyTorch · Accelerate · Colab A100  | Fine-tuning         |
| **Audio prep**    | Whisper · pydub · noisereduce      | Dataset creation    |
| **Backend**       | FastAPI · Modal serverless GPU     | Inference API       |
| **Model storage** | Hugging Face Hub                   | Checkpoint hosting  |
| **Frontend**      | Next.js 16 · Tailwind · TypeScript | Web app             |
| **Deployment**    | Vercel + Modal                     | Zero-config hosting |

---

## Repo Structure

```
├── voice-training/
│   ├── 1_prepare_audio.py     # segment, denoise, transcribe 15h of MP3s
│   ├── 1_prepare_voice.py     # same pipeline for any speaker, parallel, with speaker filter
│   ├── find_host_ref.py       # find a podcast host's voice across episodes
│   └── 3_prepare_new.py       # incrementally add new recordings
│
├── f5-training/
│   ├── prepare_dataset.py     # convert LJSpeech CSV → F5-TTS format
│   └── train.py               # fine-tuning entry point
│
├── tts-service/
│   ├── modal_app.py           # serverless GPU inference (production)
│   ├── strip_checkpoint.py    # 5.4 GB training checkpoint -> 1.35 GB EMA-only
│   └── main.py                # local FastAPI server (development)
│
└── web/
    └── app/page.tsx           # streaming playback UI
```

---

## Run Locally

**Backend**

```bash
cd tts-service
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python main.py          # → http://localhost:8000
```

**Frontend**

```bash
cd web
npm install
echo "NEXT_PUBLIC_TTS_URL=http://localhost:8000" > .env.local
npm run dev             # → http://localhost:3000
```

---

## Results

Each fine-tuned voice model captures the speaker's unique accent, cadence, and speech patterns noticeably better than zero-shot synthesis. Fine-tuning on hours of speaker-specific audio bakes phoneme-level details into the model weights.

**Try the [live demo](https://pagespeaks.vercel.app)** — paste any text, select a voice, and hear your words read aloud in that speaker's voice. Compare to real recordings side-by-side.
