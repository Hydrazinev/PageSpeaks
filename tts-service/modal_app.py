import os
import io
import modal
import torch
import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# ── Speaker registry ─────────────────────────────────────────────────────────
# To add a new speaker:
#   1. Train an F5-TTS model and upload to HuggingFace
#   2. Add an entry here with repo, model file, ref audio filename, and ref text
#   3. Re-deploy: modal deploy tts-service/modal_app.py
SPEAKERS = {
    "osho": {
        "repo": "Hydrazinenv/osho-tts-model",
        "model_file": "model_infer.pt",  # EMA-only, 1.35GB (see strip_checkpoint.py)
        "ref_audio": "ref_01.wav",
        "ref_text": "It is the mind that has been trained into Aristotelian logic.",
    },
    "morgan": {
        "repo": "Hydrazinenv/morgan-tts-model",
        "model_file": "model_infer.pt",  # EMA-only, 1.35GB (see strip_checkpoint.py)
        "ref_audio": "ref_morgan_short.wav",
        "ref_text": "How did the universe begin? We've all heard of the Big Bang, but how do we really know that's the way it was? I mean, after all, nobody was around to see it happen.",
        "nfe_step": 48,
    },
    "rogan": {
        "repo": "Hydrazinenv/rogan-tts-model",
        "model_file": "model_infer.pt",  # EMA-only, 1.35GB (stripped in rogan_train.ipynb)
        "ref_audio": "ref_rogan.wav",
        "nfe_step": 48,  # 64 scored best locally (0.959 vs 0.953 ASR confidence); 48 keeps T4 latency down
        "cfg_strength": 2.5,
        "ref_text": "You have the least charitable position on everyone who is opposite of you or in conflict with you. And there is no redemption.",
    },
}

# ── Joe Rogan on VoxCPM2 + our LoRA (Dec 2026) ──────────────────────────────
# Our LoRA (step 500 of the VoxCPM2 fine-tune) beat the F5 model on voice match
# (ECAPA 0.865-0.880 vs 0.842) and word errors (1.9% vs 2.7%). It runs in its own
# GPU container (different torch/deps from F5). If it fails, rogan falls back to F5.
ROGAN_VOX = {
    "enabled": True,
    "lora_dir": "/models/rogan-vox/step_0000500",
    "ref_audio": "/models/rogan-vox/ref_rogan_vox.wav",  # rogan_120180.wav, picked by reference search
    "ref_text": "hunting your property. The death threats that she got were so terrifying that she abandoned the whole thing. And I don't know what happened to her alpaca farm or what they wound up doing.",
    "timesteps": 32,
    "tempo": 0.86,  # VoxCPM2 talks ~4.1 words/s; real Joe ~3.45
    # Treble cut: raw output had ~3x real Joe's energy above 8 kHz (heard as an "electric" edge).
    # This brings it to real-Joe level (0.84% vs 1.01%) with no loss in voice match.
    "eq": "highshelf=f=6500:g=-7,lowpass=f=11000",
    "max_chars": 250,
}
VOXCPM_COMMIT = "300e4260b509066151d623dc9c0aa922cf82232b"

vox_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["git", "ffmpeg"])
    .run_commands(
        f"git clone -q https://github.com/OpenBMB/VoxCPM.git /opt/VoxCPM && cd /opt/VoxCPM && git checkout -q {VOXCPM_COMMIT}",
        # torch, torchaudio and torchcodec must come from the same release, or torchaudio fails to load
        "printf 'torch==2.11.0\\ntorchaudio==2.11.0\\ntorchcodec==0.11.1\\n' > /opt/torch-pins.txt",
        "pip install -q -r /opt/torch-pins.txt",
        "pip install -q -c /opt/torch-pins.txt -e /opt/VoxCPM",
        "pip uninstall -y -q torchvision || true",
        "python -c 'import torch, torchaudio, voxcpm; print(\"versions\", torch.__version__, torchaudio.__version__)'",
    )
    .pip_install(["fastapi"])
    .env({"HF_HOME": "/models/hf"})
)


def split_text(text: str, max_chars: int) -> list[str]:
    """Sentence groups of at most max_chars (long sentences split at commas, then words)."""
    import re
    sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x.strip()]
    pieces = []
    for sent in sentences:
        if len(sent) <= max_chars:
            pieces.append(sent)
            continue
        cur = ""
        for word in re.split(r"(?<=,)\s+|\s+", sent):
            if cur and len(cur) + 1 + len(word) > max_chars:
                pieces.append(cur)
                cur = word
            else:
                cur = f"{cur} {word}".strip()
        if cur:
            pieces.append(cur)
    groups, cur = [], ""
    for piece in pieces:
        if cur and len(cur) + 1 + len(piece) > max_chars:
            groups.append(cur)
            cur = piece
        else:
            cur = f"{cur} {piece}".strip()
    if cur:
        groups.append(cur)
    return groups


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["ffmpeg"])
    .pip_install(["f5-tts", "soundfile", "numpy", "huggingface_hub", "fastapi"])
)

volume = modal.Volume.from_name("osho-model-cache", create_if_missing=True)

app = modal.App("osho-tts")


@app.cls(
    gpu="L4",
    image=vox_image,
    volumes={"/models": volume},
    scaledown_window=300,
    timeout=300,
)
class RoganVox:
    @modal.enter()
    def load(self):
        import sys
        sys.path.insert(0, "/opt/VoxCPM/src")
        from voxcpm import VoxCPM

        self.model = VoxCPM.from_pretrained(
            "openbmb/VoxCPM2", load_denoiser=False, optimize=True, lora_weights_path=ROGAN_VOX["lora_dir"]
        )
        self.sr = self.model.tts_model.sample_rate
        volume.commit()  # keep the downloaded base model in the volume for next cold start

    @modal.method()
    def synth(self, text: str, speed: float = 1.0) -> bytes:
        import subprocess
        cfg = ROGAN_VOX
        gap = np.zeros(int(0.15 * self.sr), dtype=np.float32)
        parts = []
        for chunk in split_text(text, cfg["max_chars"]):
            a = self.model.generate(
                text=chunk,
                prompt_wav_path=cfg["ref_audio"],
                prompt_text=cfg["ref_text"],
                reference_wav_path=cfg["ref_audio"],
                inference_timesteps=cfg["timesteps"],
            )
            parts += [np.asarray(a, dtype=np.float32).squeeze(), gap]
        wav = np.concatenate(parts[:-1])
        buf = io.BytesIO()
        sf.write(buf, wav, samplerate=self.sr, format="WAV")
        tempo = min(2.0, max(0.5, cfg["tempo"] * speed))
        filters = f"atempo={tempo:.3f},{cfg['eq']}" if abs(tempo - 1.0) >= 0.01 else cfg["eq"]
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-filter:a", filters, "-f", "wav", "pipe:1"],
            input=buf.getvalue(), capture_output=True, check=True,
        )
        return out.stdout


@app.cls(
    gpu="T4",
    image=image,
    volumes={"/models": volume},
    scaledown_window=300,
    timeout=300,  # rogan waits on the VoxCPM container, whose cold start takes ~2-3 min
)
class OshoTTS:
    @modal.enter()
    def load(self):
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        from pathlib import Path
        from huggingface_hub import hf_hub_download
        import shutil

        # Pre-download all speaker assets into /models/<speaker>/
        for speaker, cfg in SPEAKERS.items():
            speaker_dir = Path(f"/models/{speaker}")
            speaker_dir.mkdir(parents=True, exist_ok=True)

            ckpt_path = speaker_dir / cfg["model_file"]
            ref_path = speaker_dir / cfg["ref_audio"]

            if not ckpt_path.exists():
                print(f"Downloading {speaker} checkpoint from HF Hub...")
                src = hf_hub_download(cfg["repo"], cfg["model_file"])
                shutil.copy(src, ckpt_path)

            if not ref_path.exists():
                print(f"Downloading {speaker} reference audio from HF Hub...")
                src = hf_hub_download(cfg["repo"], cfg["ref_audio"])
                shutil.copy(src, ref_path)

        volume.commit()

        # Lazy model cache — models load on first request to conserve VRAM
        self._models: dict = {}
        print("Speaker assets ready. Models will load on first request.")

    def _get_model(self, speaker: str):
        if speaker not in self._models:
            from pathlib import Path
            from f5_tts.api import F5TTS

            cfg = SPEAKERS[speaker]
            ckpt_path = str(Path(f"/models/{speaker}") / cfg["model_file"])
            print(f"Loading {speaker} model into GPU...")
            self._models[speaker] = F5TTS(ckpt_file=ckpt_path, device="cuda")
            print(f"{speaker} model ready.")
        return self._models[speaker]

    @modal.asgi_app()
    def web(self):
        fastapi_app = FastAPI(title="Voice TTS")
        fastapi_app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )

        get_model = self._get_model

        class SynthRequest(BaseModel):
            text: str
            speed: float = 1.0
            speaker: str = "osho"

        @fastapi_app.get("/health")
        def health():
            return {"status": "ok", "speakers": list(SPEAKERS.keys())}

        @fastapi_app.post("/synthesize")
        async def synthesize(req: SynthRequest):
            if not req.text.strip():
                raise HTTPException(400, "Text is empty")
            if len(req.text) > 5000:
                raise HTTPException(400, "Text too long (max 5000 chars)")
            if req.speaker not in SPEAKERS:
                raise HTTPException(400, f"Unknown speaker '{req.speaker}'. Valid: {list(SPEAKERS.keys())}")

            if req.speaker == "rogan" and ROGAN_VOX["enabled"]:
                try:
                    data = await RoganVox().synth.remote.aio(req.text, req.speed)
                    return StreamingResponse(io.BytesIO(data), media_type="audio/wav", headers={"X-Engine": "voxcpm2"})
                except Exception as e:
                    print(f"VoxCPM2 failed, falling back to F5: {e!r}")
                    req.speed = req.speed * 1.15  # the F5 Joe model sounded right at 1.15x

            cfg = SPEAKERS[req.speaker]
            tts = get_model(req.speaker)
            ref_file = str(f"/models/{req.speaker}/{cfg['ref_audio']}")
            ref_text = cfg["ref_text"]

            wav, sr, _ = tts.infer(
                ref_file=ref_file,
                ref_text=ref_text,
                gen_text=req.text,
                speed=req.speed,
                nfe_step=cfg.get("nfe_step", 32),
                cfg_strength=cfg.get("cfg_strength", 2.0),
            )
            if isinstance(wav, torch.Tensor):
                wav = wav.cpu().numpy()
            wav = np.array(wav, dtype=np.float32)
            buf = io.BytesIO()
            sf.write(buf, wav, samplerate=sr, format="WAV")
            buf.seek(0)
            return StreamingResponse(buf, media_type="audio/wav")

        return fastapi_app


@app.local_entrypoint()
def test_vox(text: str = "Look, I'm not saying it's aliens. But if you look at the evidence, it's pretty compelling, man. That's what's crazy about it."):
    """modal run tts-service/modal_app.py::test_vox  (times the Joe model without touching the live app)"""
    import time
    vox = RoganVox()
    for label, t in [("warm-up", "Hello there."), ("short", text), ("long", " ".join([text] * 4))]:
        start = time.time()
        data = vox.synth.remote(t, 1.0)
        secs = time.time() - start
        audio, sr = sf.read(io.BytesIO(data))
        open(f"/private/tmp/claude-501/s/288205172264/scratchpad/vox_{label}.wav", "wb").write(data)
        print(f"{label:8} {len(t):4} chars -> {len(audio)/sr:5.1f}s audio in {secs:5.1f}s")
