"""
Audio Preparation Pipeline — any speaker (generalized from 1_prepare_morgan.py)
Usage: python 1_prepare_voice.py <slug> <source_dir> [threshold]
  Reference embedding: reference_clips/<slug>_embedding.npy (from find_host_ref.py)
                       or reference_clips/ref_<slug>.wav
- Converts MP3s to 22050Hz mono WAV
- Filters segments by speaker similarity (resemblyzer) — keeps only the target speaker
- Denoises with noisereduce
- Segments into 2-12 second clips (splits on silence)
- Transcribes each clip with mlx-whisper (Apple Silicon native, ~10x faster)
- Outputs dataset/<slug>/wavs/*.wav + dataset/<slug>/metadata.csv (LJSpeech format)
"""

import os
import sys
import csv
import time
import torch
import noisereduce as nr
import numpy as np
from pathlib import Path
from pydub import AudioSegment
from pydub.silence import split_on_silence
from tqdm import tqdm

sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)

SLUG = sys.argv[1]
SOURCE_DIR = Path(sys.argv[2]).resolve()
DATASET_DIR = Path(__file__).parent / "dataset" / SLUG
WAVS_DIR = DATASET_DIR / "wavs"
REF_CLIP_PATH = Path(__file__).parent / "reference_clips" / f"ref_{SLUG}.wav"
REF_EMB_PATH = Path(__file__).parent / "reference_clips" / f"{SLUG}_embedding.npy"
SAMPLE_RATE = 22050
MIN_CLIP_MS = 2000
MAX_CLIP_MS = 12000
# Cosine similarity threshold — lower to ~0.72 if too aggressive, raise to 0.82 to be stricter
SIMILARITY_THRESHOLD = float(sys.argv[3]) if len(sys.argv) > 3 else 0.78

WAVS_DIR.mkdir(parents=True, exist_ok=True)


def banner(msg: str):
    print(f"\n{'─' * 60}", flush=True)
    print(f"  {msg}", flush=True)
    print(f"{'─' * 60}", flush=True)


def load_encoder(device=None):
    from resemblyzer import VoiceEncoder

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"  Loading speaker encoder on {device}...", end=" ", flush=True)
    t0 = time.time()
    encoder = VoiceEncoder(device)
    print(f"done ({time.time() - t0:.1f}s)", flush=True)
    return encoder


def get_reference_embedding(encoder, mp3_files: list[Path]) -> np.ndarray:
    from resemblyzer import preprocess_wav

    if REF_EMB_PATH.exists():
        print(f"  Reference embedding: {REF_EMB_PATH.name}", flush=True)
        return np.load(REF_EMB_PATH)
    if REF_CLIP_PATH.exists():
        print(f"  Reference: {REF_CLIP_PATH.name}", flush=True)
        wav = preprocess_wav(REF_CLIP_PATH)
    else:
        first = mp3_files[0]
        print(f"  No reference — auto-extracting from: {first.name} (2–32s)", flush=True)
        audio = AudioSegment.from_mp3(first)
        segment = audio[2000:32000].set_channels(1).set_frame_rate(16000)
        samples = np.array(segment.get_array_of_samples()).astype(np.float32) / 32768.0
        wav = preprocess_wav(samples, source_sr=16000)

    embedding = encoder.embed_utterance(wav)
    print(f"  Reference embedding ready.", flush=True)
    return embedding


def is_target_speaker(chunk, ref_embedding, encoder, threshold):
    from resemblyzer import preprocess_wav

    samples = np.array(chunk.get_array_of_samples()).astype(np.float32) / 32768.0
    if len(samples) < 16000 * 0.8:
        return False, 0.0
    wav = preprocess_wav(samples, source_sr=chunk.frame_rate)
    embedding = encoder.embed_utterance(wav)
    similarity = float(np.dot(ref_embedding, embedding))
    return similarity >= threshold, similarity


def segment_audio(mp3_path: Path) -> list[AudioSegment]:
    audio = AudioSegment.from_mp3(mp3_path)
    audio = audio.set_channels(1).set_frame_rate(SAMPLE_RATE)
    chunks = split_on_silence(
        audio,
        min_silence_len=400,
        silence_thresh=-40,
        keep_silence=150,
    )
    merged, current = [], None
    for chunk in chunks:
        if current is None:
            current = chunk
        elif len(current) + len(chunk) <= MAX_CLIP_MS:
            current += chunk
        else:
            if len(current) >= MIN_CLIP_MS:
                merged.append(current)
            current = chunk if len(chunk) <= MAX_CLIP_MS else None
    if current and len(current) >= MIN_CLIP_MS:
        merged.append(current)
    return merged


def filter_by_speaker(chunks, ref_embedding, encoder):
    kept, similarities = [], []
    bar = tqdm(chunks, desc="  Speaker filter", unit="clip", leave=False, ncols=80)
    for chunk in bar:
        match, sim = is_target_speaker(chunk, ref_embedding, encoder, SIMILARITY_THRESHOLD)
        similarities.append(sim)
        if match:
            kept.append(chunk)
        bar.set_postfix(kept=len(kept), sim=f"{sim:.2f}")
    tqdm.write(
        f"  ✓ Speaker filter: {len(kept)}/{len(chunks)} kept "
        f"(threshold={SIMILARITY_THRESHOLD}) "
        f"avg={np.mean(similarities):.2f} "
        f"min={np.min(similarities):.2f} "
        f"max={np.max(similarities):.2f}"
    )
    return kept


def save_and_denoise(chunks, clip_index_start):
    import soundfile as sf

    paths = []
    bar = tqdm(chunks, desc="  Denoise & save", unit="clip", leave=False, ncols=80)
    for i, chunk in enumerate(bar):
        wav_name = f"{SLUG}_{clip_index_start + i:05d}"
        wav_path = WAVS_DIR / f"{wav_name}.wav"
        chunk.export(str(wav_path), format="wav")
        data, sr = sf.read(str(wav_path))
        if data.ndim > 1:
            data = data[:, 0]
        noise_sample = data[: int(sr * 0.3)]
        denoised = nr.reduce_noise(y=data, sr=sr, y_noise=noise_sample, prop_decrease=0.75)
        sf.write(str(wav_path), denoised, sr)
        paths.append(wav_path)
        bar.set_postfix(saved=len(paths))
    tqdm.write(f"  ✓ Saved {len(paths)} denoised WAVs")
    return paths


def transcribe_clips(wav_paths: list[Path]) -> dict[str, str]:
    import mlx_whisper

    results = {}
    total = len(wav_paths)
    t0 = time.time()

    bar = tqdm(wav_paths, desc="  Transcribing", unit="clip", ncols=80)
    for i, wav_path in enumerate(bar):
        result = mlx_whisper.transcribe(
            str(wav_path),
            path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
            language="en",
        )
        text = result["text"].strip()
        if len(text.split()) >= 3:
            results[wav_path.stem] = text

        elapsed = time.time() - t0
        rate = (i + 1) / elapsed if elapsed > 0 else 0
        eta = (total - i - 1) / rate if rate > 0 else 0
        bar.set_postfix(
            kept=len(results),
            rate=f"{rate:.1f}/s",
            eta=f"{eta/60:.0f}m",
        )

    elapsed = time.time() - t0
    tqdm.write(
        f"  ✓ Transcription done: {len(results)}/{total} kept "
        f"in {elapsed/60:.1f} min ({total/elapsed:.1f} clips/s)"
    )
    return results


WORKERS = int(os.environ.get("PREP_WORKERS", "3"))


def process_file(job):
    """Worker: segment + speaker-filter + denoise one source file. Clip ids are
    file_index*10000 + n so parallel workers never collide."""
    file_index, mp3_path, ref_embedding = job
    done = sorted(w for w in WAVS_DIR.glob(f"{SLUG}_*.wav")
                  if int(w.stem.rsplit("_", 1)[1]) // 10000 == file_index)
    if done:  # resume: this file finished in an earlier run
        print(f"  skip {mp3_path.name}: {len(done)} clips already saved", flush=True)
        return done
    encoder = load_encoder()  # MPS — CPU embedding was ~7x slower
    chunks = segment_audio(mp3_path)
    chunks = filter_by_speaker(chunks, ref_embedding, encoder)
    saved = save_and_denoise(chunks, file_index * 10000)
    print(f"  done {mp3_path.name}: {len(saved)} clips kept", flush=True)
    return saved


def main():
    banner(f"{SLUG.upper()} — AUDIO PREP PIPELINE")
    print(f"  Source : {SOURCE_DIR}", flush=True)
    print(f"  Output : {DATASET_DIR}", flush=True)

    mp3_files = sorted(SOURCE_DIR.glob("*.mp3"))
    print(f"  Found {len(mp3_files)} MP3 files", flush=True)

    if not mp3_files:
        print(f"ERROR: No MP3 files found in {SOURCE_DIR}", flush=True)
        sys.exit(1)

    banner("STEP 1 — SPEAKER ENCODER")
    encoder = load_encoder()
    ref_embedding = get_reference_embedding(encoder, mp3_files)

    banner("STEP 2 — SEGMENT + FILTER + DENOISE")
    all_wav_paths = []
    clip_index = 0
    from concurrent.futures import ProcessPoolExecutor

    print(f"  {WORKERS} parallel workers", flush=True)
    jobs = [(i, p, ref_embedding) for i, p in enumerate(mp3_files)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for saved in pool.map(process_file, jobs):
            all_wav_paths.extend(saved)

    total_duration_h = sum(
        len(AudioSegment.from_wav(str(p))) for p in all_wav_paths
    ) / 1000 / 3600
    banner(f"STEP 3 — TRANSCRIBE  ({len(all_wav_paths)} clips, ~{total_duration_h:.1f}h)")
    print("  Using mlx-whisper on Apple Silicon (Metal)", flush=True)
    transcriptions = transcribe_clips(all_wav_paths)

    banner("STEP 4 — WRITE METADATA CSV")
    metadata_path = DATASET_DIR / "metadata.csv"
    kept = 0
    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="|")
        for wav_path in all_wav_paths:
            stem = wav_path.stem
            if stem in transcriptions:
                writer.writerow([stem, transcriptions[stem], transcriptions[stem]])
                kept += 1
            else:
                wav_path.unlink()

    banner("DONE")
    print(f"  Clips kept : {kept}", flush=True)
    print(f"  Dataset    : {DATASET_DIR}", flush=True)
    print(f"  Metadata   : {metadata_path}", flush=True)
    print("", flush=True)
    print("  Next steps:", flush=True)
    print(f"    1. Pick a clean 20-30s clip from dataset/{SLUG}/wavs/ as ref_{SLUG}.wav", flush=True)
    print("    2. Note its exact transcript — needed for modal_app.py", flush=True)
    print(f"    3. Run: python f5-training/prepare_voice.py {SLUG}", flush=True)
    print("", flush=True)
    print(f"  Tip: threshold is {SIMILARITY_THRESHOLD} — lower to 0.72 if too few clips kept,", flush=True)
    print("       raise to 0.82 if other voices slipped through.", flush=True)


if __name__ == "__main__":
    main()
