"use client";

import { useState, useRef, useEffect } from "react";

// ── Config ───────────────────────────────────────────────────────────────────

const CHUNK_SIZE = 800;
const MAX_CHARS = 5000;
const TTS_URL = process.env.NEXT_PUBLIC_TTS_URL ?? "http://localhost:8000";

type Voice = "osho" | "morgan" | "rogan";
type Status = "idle" | "loading" | "playing" | "paused" | "done" | "error";

const SPEED_DEFAULTS: Record<Voice, number> = { osho: 1.0, morgan: 0.8, rogan: 1.0 };

const VOICE_OPTIONS: { id: Voice | "rogan"; label: string; soon?: boolean }[] =
  [
    { id: "osho", label: "Osho" },
    { id: "morgan", label: "Morgan Freeman" },
    { id: "rogan", label: "Joe Rogan" },
  ];

const VOICES: Record<
  Voice,
  {
    name: string;
    photo: string;
    photoAlt: string;
    credit: string;
    caption: string;
    placeholder: string;
    sample: string;
    realAudio: string;
    aboutName: string;
    aboutBio: string;
    howItWorks: string;
    steps: { title: string; body: string }[];
    quotes: string[];
  }
> = {
  osho: {
    name: "Osho",
    photo: "/speakers/osho.jpg",
    photoAlt: "Osho in a knitted cap and robe, raising both hands to a crowd",
    credit: "Photo: Marcel Antonisse / Anefo, Nationaal Archief (CC0)",
    caption: "Fine-tuned on 19 hours of lectures",
    placeholder: "Paste a passage, a chapter, or a whole book…",
    sample: "It is the mind that has been trained into Aristotelian logic.",
    realAudio: "/osho_real.wav",
    aboutName: "Osho (1931–1990)",
    aboutBio:
      "Born Chandra Mohan Jain in India, Osho was a philosopher and mystic, and one of the most prolific spiritual speakers of the twentieth century. Speaking without notes for over two decades, he left behind more than 600 volumes of transcribed talks on Zen, Taoism, Sufism, Western philosophy and the nature of consciousness.",
    howItWorks:
      "F5-TTS, a flow-matching voice model, was fine-tuned on 19 hours of Osho's lectures: split on silence, denoised and transcribed with Whisper. It runs on a serverless GPU and streams audio part by part, so playback starts within seconds.",
    steps: [
      {
        title: "A short clip wasn't enough",
        body: "F5-TTS can copy a voice from a 10-second clip with no training. The pitch and rhythm came close, but the accent was wrong: a short clip doesn't cover every sound, so the model fills the gaps with standard English.",
      },
      {
        title: "19 hours of lectures",
        body: "A pipeline split the lectures on silence, denoised each clip and transcribed it with Whisper, giving 6,676 training samples. Fine-tuning on a Colab A100 built the accent into the model itself.",
      },
      {
        title: "A GPU only when needed",
        body: "The model lives on Hugging Face Hub. Modal caches it and runs it on a T4 GPU only when a request comes in, so it costs nothing while idle. Audio streams back part by part as it's generated.",
      },
    ],
    quotes: [
      "The real question is not whether life exists after death. The real question is whether you are alive before death.",
      "Be — don't try to become.",
      "Life begins where fear ends.",
      "Creativity is the greatest rebellion in existence.",
      "If you love a flower, don't pick it up. Because if you pick it up it dies and it ceases to be what you love.",
      "Whenever you are in doubt, existence has a way of making things clear to you — if you are open.",
    ],
  },
  morgan: {
    name: "Morgan Freeman",
    photo: "/speakers/morgan.jpg",
    photoAlt: "Morgan Freeman smiling, 2006",
    credit: "Photo: David Sifry (CC BY 2.0)",
    caption: "Fine-tuned on 5.5 hours of narration",
    placeholder: "Paste a script, a story, or a documentary scene…",
    sample:
      "How did the universe begin? We’ve all heard of the Big Bang, but how do we really know that’s the way it was?",
    realAudio: "/morgan_real.wav",
    aboutName: "Morgan Freeman (b. 1937)",
    aboutBio:
      "Morgan Freeman is one of the most recognised voices in film, narrating everything from The Shawshank Redemption to March of the Penguins. His deep, measured delivery has become shorthand for calm authority.",
    howItWorks:
      "F5-TTS was fine-tuned on 5.5 hours of Morgan Freeman's narration: segmented, denoised, and filtered with speaker verification so only his voice remained. It shares a serverless GPU with the other voices and streams audio part by part.",
    steps: [
      {
        title: "A short clip wasn't enough",
        body: "Copying the voice from a short clip came out too fast and too flat. A voice this distinctive needed real training data.",
      },
      {
        title: "5.5 hours of narration",
        body: "Documentaries, audiobooks and interviews were collected, then a speaker-verification step using resemblyzer kept only the clips where Morgan Freeman is speaking.",
      },
      {
        title: "Sharing one GPU",
        body: "Each voice model is trimmed to its inference weights, so several fit on the same Modal T4 GPU. Each loads on its first request and stays cached.",
      },
    ],
    quotes: [
      "Was I always going to be here? No. I was not. I chose to be here.",
      "Challenge yourself; it's the only path which leads to growth.",
      "How do we change the world? One random act of kindness at a time.",
      "Learning how to be still, to really be still and let life happen — that stillness becomes a radiance.",
      "The best way to guarantee a loss is to quit.",
    ],
  },
  rogan: {
    name: "Joe Rogan",
    photo: "/speakers/rogan.jpg",
    photoAlt: "Joe Rogan smiling, in a black shirt, 2026",
    credit: "Photo: The White House, 2026 (public domain), cropped",
    caption: "Fine-tuned on 13 hours of podcast conversation",
    placeholder: "Paste a rant, a story, or a wild theory…",
    sample:
      "You have the least charitable position on everyone who is opposite of you or in conflict with you. And there is no redemption.",
    realAudio: "/rogan_real.wav",
    aboutName: "Joe Rogan (b. 1967)",
    aboutBio:
      "Joe Rogan is a comedian, UFC commentator and host of The Joe Rogan Experience, one of the most listened-to podcasts in the world. His long-form conversations, often three hours or more, cover science, comedy, fighting, psychedelics and whatever comes up along the way.",
    howItWorks:
      "VoxCPM2, a 2.3-billion-parameter voice model, was fine-tuned with LoRA on 13 hours of Joe Rogan's speech from 18 podcast episodes. Speaker verification separated his voice from his guests', so the model learned only him. It runs on its own serverless GPU and streams audio part by part.",
    steps: [
      {
        title: "Finding one voice in a conversation",
        body: "A podcast is two people talking over each other. A voice fingerprint built from what stays the same across episodes with different guests picked out Joe's voice, and a strict similarity cutoff dropped every clip where a guest was speaking.",
      },
      {
        title: "Picking the best checkpoint",
        body: "Eighteen episodes became 5,147 clean clips. LoRA fine-tuning ran on a Colab A100, and every checkpoint was scored on sentences held out from training. Training longer made the voice drift, so the model stops at step 500, about 15 minutes in.",
      },
      {
        title: "Choosing the sample clip",
        body: "The model hears a short clip of Joe each time it speaks. Nineteen candidate clips were each used to generate the same sentences, and the clip whose output measured closest to the real Joe won. Speech is then slowed slightly to match his natural pace.",
      },
    ],
    quotes: [
      "It's entirely possible.",
      "Be the hero of your own movie.",
      "If you are the greatest, why would you go around talking about it?",
      "Pull that up, Jamie.",
    ],
  },
};
// ── Helpers ──────────────────────────────────────────────────────────────────

function chunkText(text: string): string[] {
  const sentences = text.match(/[^.!?]+[.!?]+[\s]*/g) ?? [text];
  const chunks: string[] = [];
  let current = "";
  for (const sentence of sentences) {
    if ((current + sentence).length > CHUNK_SIZE) {
      if (current.trim()) chunks.push(current.trim());
      current = sentence;
    } else {
      current += sentence;
    }
  }
  if (current.trim()) chunks.push(current.trim());
  return chunks;
}

function writeString(view: DataView, offset: number, str: string) {
  for (let i = 0; i < str.length; i++)
    view.setUint8(offset + i, str.charCodeAt(i));
}

function encodeWAV(buffer: AudioBuffer): ArrayBuffer {
  const samples = buffer.getChannelData(0);
  const byteLen = 44 + samples.length * 2;
  const ab = new ArrayBuffer(byteLen);
  const v = new DataView(ab);
  writeString(v, 0, "RIFF");
  v.setUint32(4, byteLen - 8, true);
  writeString(v, 8, "WAVE");
  writeString(v, 12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, buffer.sampleRate, true);
  v.setUint32(28, buffer.sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  writeString(v, 36, "data");
  v.setUint32(40, samples.length * 2, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++, off += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return ab;
}

function formatTime(s: number) {
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

function PlayIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
      <path d="M8 5l11 7-11 7z" fill="currentColor" />
    </svg>
  );
}

function PauseIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
      <path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z" fill="currentColor" />
    </svg>
  );
}

function Spinner() {
  return (
    <svg
      width="20"
      height="20"
      viewBox="0 0 24 24"
      aria-hidden="true"
      className="animate-spin"
    >
      <circle
        cx="12"
        cy="12"
        r="9"
        fill="none"
        stroke="currentColor"
        strokeOpacity="0.25"
        strokeWidth="2.5"
      />
      <path
        d="M21 12a9 9 0 0 0-9-9"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.5"
        strokeLinecap="round"
      />
    </svg>
  );
}

// ── Voice portrait ───────────────────────────────────────────────────────────

function VoiceMedia({ voice }: { voice: Voice }) {
  const v = VOICES[voice];
  return (
    <figure
      key={voice}
      className="media-in relative aspect-[4/5] overflow-hidden rounded-[18px] bg-(--sand) lg:aspect-auto lg:h-full lg:min-h-[560px]"
    >
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={v.photo}
        alt={v.photoAlt}
        className="absolute inset-0 h-full w-full object-cover"
        style={{ objectPosition: "var(--photo-pos)" }}
      />
      <div aria-hidden="true" className="absolute inset-x-0 bottom-0 h-48 bg-gradient-to-t from-black/85 via-black/40 to-transparent" />
      <figcaption className="absolute right-6 bottom-5 left-6 text-white">
        <span className="block text-sm">{v.caption}</span>
        <span className="mt-1 block text-[11px] text-white/75">{v.credit}</span>
      </figcaption>
    </figure>
  );
}

// ── Compare: original recording vs the model ─────────────────────────────────

function Compare({ voice }: { voice: Voice }) {
  const v = VOICES[voice];
  const [aiUrl, setAiUrl] = useState<string | null>(null);
  const [state, setState] = useState<"idle" | "loading" | "error">("idle");

  useEffect(
    () => () => {
      if (aiUrl) URL.revokeObjectURL(aiUrl);
    },
    [aiUrl],
  );

  async function generate() {
    setState("loading");
    try {
      const res = await fetch(`${TTS_URL}/synthesize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: v.sample.replace(/’/g, "'"),
          speed: 1.0,
          speaker: voice,
        }),
      });
      if (!res.ok) throw new Error(String(res.status));
      setAiUrl(URL.createObjectURL(await res.blob()));
      setState("idle");
    } catch {
      setState("error");
    }
  }

  return (
    <section
      id="compare"
      className="mx-auto max-w-6xl px-6 py-20 md:px-14 md:py-28"
    >
      <h2 className="serif text-4xl md:text-5xl">Real or model?</h2>
      <p className="mt-3 max-w-[52ch] leading-relaxed text-(--muted)">
        The same sentence twice: first from an original recording, then from the
        fine-tuned model.
      </p>
      <p className="serif mt-10 max-w-[40ch] text-2xl leading-snug italic md:text-3xl">
        “{v.sample}”
      </p>
      <div className="mt-10 grid gap-6 md:grid-cols-2">
        <div className="rounded-2xl bg-(--paper) p-6">
          <p className="mb-4 text-sm text-(--muted)">Original recording</p>
          <audio controls src={v.realAudio} preload="none" />
        </div>
        <div className="rounded-2xl bg-(--paper) p-6">
          <p className="mb-4 text-sm text-(--muted)">The model</p>
          {aiUrl ? (
            <audio controls src={aiUrl} autoPlay />
          ) : (
            <div className="flex flex-wrap items-center gap-4">
              <button
                onClick={generate}
                disabled={state === "loading"}
                className="inline-flex h-10 items-center gap-2 rounded-full bg-(--accent) px-5 text-sm font-medium text-(--on-accent) transition-colors hover:bg-(--accent-hover) disabled:opacity-60"
              >
                {state === "loading" ? <Spinner /> : <PlayIcon />}
                {state === "loading" ? "Generating…" : "Generate it"}
              </button>
              {state === "error" && (
                <span role="alert" className="text-sm text-(--error)">
                  The voice server didn’t answer. Try again in a minute.
                </span>
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

// ── Page ─────────────────────────────────────────────────────────────────────

export default function Home() {
  const [voice, setVoice] = useState<Voice>("osho");
  const [text, setText] = useState("");
  const [status, setStatus] = useState<Status>("idle");
  const [progress, setProgress] = useState(0);
  const [totalChunks, setTotalChunks] = useState(0);
  const [speed, setSpeed] = useState(SPEED_DEFAULTS.osho);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [downloading, setDownloading] = useState(false);
  const [quote, setQuote] = useState(VOICES.osho.quotes[0]);

  const speedRef = useRef(SPEED_DEFAULTS.osho);
  // Speed the current session was generated at. The backend bakes pace into the audio,
  // so playback only applies the change since then (otherwise pace is applied twice).
  const synthSpeedRef = useRef(SPEED_DEFAULTS.osho);
  const stopFlag = useRef(false);
  const pauseFlag = useRef(false);
  const currentAudio = useRef<HTMLAudioElement | null>(null);
  const abortController = useRef<AbortController | null>(null);
  const downloadBlobs = useRef<Blob[]>([]);
  const audioCache = useRef<Map<string, Blob>>(new Map());

  const v = VOICES[voice];
  const isActive =
    status === "loading" || status === "playing" || status === "paused";

  useEffect(
    () => () => {
      stopFlag.current = true;
      abortController.current?.abort();
      currentAudio.current?.pause();
    },
    [],
  );

  useEffect(() => {
    document.body.dataset.voice = voice;
  }, [voice]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select, [contenteditable]")) return;
      if (e.code === "Space") {
        e.preventDefault();
        if (status === "playing" || status === "paused") handlePause();
        else if (
          (status === "idle" || status === "done" || status === "error") &&
          text.trim()
        )
          handlePlay();
      }
      if (e.code === "Escape" && isActive) handleStop();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }); // re-bound each render so the handler sees current state

  function selectVoice(id: Voice) {
    setVoice(id);
    const quotes = VOICES[id].quotes;
    setQuote(quotes[Math.floor(Math.random() * quotes.length)]);
    handleSpeedChange(SPEED_DEFAULTS[id]);
    if (status === "done" || status === "error") setStatus("idle");
  }

  function handleSpeedChange(val: number) {
    setSpeed(val);
    speedRef.current = val;
    if (currentAudio.current) currentAudio.current.playbackRate = val / synthSpeedRef.current;
  }

  function synthesizeChunk(
    chunk: string,
    speaker: Voice,
    signal: AbortSignal,
  ): Promise<Blob> {
    const key = `${chunk}|${synthSpeedRef.current}|${speaker}`;
    const cached = audioCache.current.get(key);
    const p = cached
      ? Promise.resolve(cached)
      : fetch(`${TTS_URL}/synthesize`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: chunk,
            speed: synthSpeedRef.current,
            speaker,
          }),
          signal,
        }).then(async (res) => {
          if (!res.ok) throw new Error(`Synthesis failed (${res.status})`);
          const blob = await res.blob();
          audioCache.current.set(key, blob);
          return blob;
        });
    p.catch(() => {}); // a prefetched chunk may be aborted before anyone awaits it
    return p;
  }

  function playBlob(blob: Blob): Promise<void> {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.playbackRate = speedRef.current / synthSpeedRef.current;
      currentAudio.current = audio;
      audio.onloadedmetadata = () => setDuration(audio.duration);
      audio.ontimeupdate = () => setCurrentTime(audio.currentTime);
      audio.onended = () => {
        URL.revokeObjectURL(url);
        setCurrentTime(0);
        resolve();
      };
      audio.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error("Playback failed"));
      };
      audio.play().catch(reject);
    });
  }

  async function handlePlay() {
    const chunks = chunkText(text);
    if (!chunks.length) return;
    stopFlag.current = false;
    pauseFlag.current = false;
    downloadBlobs.current = [];
    const controller = new AbortController();
    abortController.current = controller;
    const speaker = voice;
    synthSpeedRef.current = speedRef.current;

    setTotalChunks(chunks.length);
    setProgress(0);
    setCurrentTime(0);
    setDuration(0);
    setStatus("loading");

    try {
      let next = synthesizeChunk(chunks[0], speaker, controller.signal);
      for (let i = 0; i < chunks.length; i++) {
        if (stopFlag.current) return;
        setProgress(i + 1);
        setStatus("loading");
        const blob = await next;
        if (stopFlag.current) return;
        downloadBlobs.current.push(blob); // cached chunks included, so downloads are always complete
        if (i + 1 < chunks.length)
          next = synthesizeChunk(chunks[i + 1], speaker, controller.signal);
        while (pauseFlag.current && !stopFlag.current)
          await new Promise((r) => setTimeout(r, 200));
        if (stopFlag.current) return;
        setStatus("playing");
        await playBlob(blob);
      }
      if (!stopFlag.current) setStatus("done");
    } catch {
      if (!stopFlag.current) setStatus("error");
    }
  }

  function handleStop() {
    stopFlag.current = true;
    pauseFlag.current = false;
    abortController.current?.abort();
    currentAudio.current?.pause();
    currentAudio.current = null;
    setStatus("idle");
    setProgress(0);
  }

  function handlePause() {
    if (status === "playing") {
      pauseFlag.current = true;
      currentAudio.current?.pause();
      setStatus("paused");
    } else if (status === "paused") {
      pauseFlag.current = false;
      currentAudio.current?.play();
      setStatus("playing");
    }
  }

  function handleSeek(t: number) {
    if (currentAudio.current) {
      currentAudio.current.currentTime = t;
      setCurrentTime(t);
    }
  }

  async function handleDownload() {
    if (!downloadBlobs.current.length) return;
    setDownloading(true);
    try {
      const ctx = new AudioContext();
      const buffers = await Promise.all(
        downloadBlobs.current.map(async (b) =>
          ctx.decodeAudioData(await b.arrayBuffer()),
        ),
      );
      const total = buffers.reduce((s, b) => s + b.length, 0);
      const merged = ctx.createBuffer(1, total, buffers[0].sampleRate);
      const ch = merged.getChannelData(0);
      let off = 0;
      for (const b of buffers) {
        ch.set(b.getChannelData(0), off);
        off += b.length;
      }
      await ctx.close();
      const url = URL.createObjectURL(
        new Blob([encodeWAV(merged)], { type: "audio/wav" }),
      );
      const a = document.createElement("a");
      a.href = url;
      a.download = `${voice}-pagespeaks.wav`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } finally {
      setDownloading(false);
    }
  }

  function mainButton() {
    if (status === "playing" || status === "paused") handlePause();
    else if (status !== "loading") handlePlay();
  }

  const mainLabel =
    status === "playing"
      ? "Pause"
      : status === "paused"
        ? "Resume"
        : status === "loading"
          ? "Preparing audio"
          : "Play";

  const statusLine =
    status === "loading"
      ? `Preparing part ${progress} of ${totalChunks}…`
      : status === "playing"
        ? `Reading part ${progress} of ${totalChunks}`
        : status === "paused"
          ? `Paused on part ${progress} of ${totalChunks}`
          : "";

  return (
    <main className="min-h-screen">
      {/* ── Header ─────────────────────────────────────────────────────────── */}
      <header className="mx-auto flex max-w-6xl items-baseline justify-between gap-6 px-6 pt-7 md:px-14">
        <a href="#" className="serif text-2xl text-(--ink) no-underline">
          PageSpeaks
        </a>
        <nav
          aria-label="Sections"
          className="hidden gap-8 text-sm text-(--muted) md:flex"
        >
          <a href="#listen" className="hover:text-(--ink)">
            Listen
          </a>
          <a href="#compare" className="hover:text-(--ink)">
            Real or model
          </a>
          <a href="#how" className="hover:text-(--ink)">
            How it was made
          </a>
          <a href="#about" className="hover:text-(--ink)">
            About
          </a>
        </nav>
      </header>

      {/* ── Player ─────────────────────────────────────────────────────────── */}
      <section
        id="listen"
        className="mx-auto grid max-w-6xl gap-10 px-6 pt-8 pb-16 md:px-14 lg:grid-cols-[minmax(0,520px)_minmax(0,1fr)] lg:gap-16 lg:pt-10"
      >
        <VoiceMedia voice={voice} />

        <div className="flex flex-col justify-center gap-8">
          <h1 className="serif text-[clamp(3rem,6.5vw,5rem)] leading-[0.98] tracking-[-0.01em]">
            Hear any text, read by {v.name}.
          </h1>

          <fieldset disabled={isActive} className="flex flex-col gap-3">
            <legend className="sr-only">Choose a voice</legend>
            {VOICE_OPTIONS.map((o) => {
              const checked = o.id === voice;
              return (
                <label
                  key={o.id}
                  className={`flex w-fit items-center gap-3 text-base ${
                    o.soon
                      ? "text-(--faint)"
                      : checked
                        ? "text-(--ink)"
                        : "cursor-pointer text-(--muted) hover:text-(--ink)"
                  }`}
                >
                  <input
                    type="radio"
                    name="voice"
                    value={o.id}
                    checked={checked}
                    disabled={o.soon}
                    onChange={() => !o.soon && selectVoice(o.id as Voice)}
                    className="peer sr-only"
                  />
                  <span
                    aria-hidden="true"
                    className={`flex h-[15px] w-[15px] items-center justify-center rounded-full border-[1.5px] peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-(--accent) ${
                      o.soon
                        ? "border-dashed border-(--faint)"
                        : checked
                          ? "border-(--accent)"
                          : "border-(--faint)"
                    }`}
                  >
                    {checked && (
                      <span className="h-[7px] w-[7px] rounded-full bg-(--accent)" />
                    )}
                  </span>
                  {o.soon ? `${o.label}, coming soon` : o.label}
                </label>
              );
            })}
          </fieldset>

          <div>
            <div className="flex items-end gap-3 rounded-2xl bg-(--paper) py-4 pr-4 pl-5 focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-(--accent)">
              <label className="flex flex-1 flex-col gap-1.5 text-xs text-(--muted)">
                Your text
                <textarea
                  rows={4}
                  maxLength={MAX_CHARS}
                  value={text}
                  onChange={(e) => setText(e.target.value.slice(0, MAX_CHARS))}
                  disabled={isActive}
                  placeholder={v.placeholder}
                  className="resize-y border-none bg-transparent p-0 text-base leading-relaxed text-(--ink) outline-none focus-visible:outline-none disabled:opacity-70"
                />
              </label>
              <button
                onClick={mainButton}
                disabled={!text.trim() || status === "loading"}
                aria-label={mainLabel}
                className="flex h-[52px] w-[52px] shrink-0 items-center justify-center rounded-full bg-(--accent) text-(--on-accent) transition-colors hover:bg-(--accent-hover) disabled:cursor-not-allowed disabled:opacity-40"
              >
                {status === "loading" ? (
                  <Spinner />
                ) : status === "playing" ? (
                  <PauseIcon />
                ) : (
                  <PlayIcon />
                )}
              </button>
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-x-8 gap-y-3 text-sm text-(--muted)">
              <label className="flex items-center gap-3">
                Pace
                <input
                  type="range"
                  min={0.5}
                  max={1.5}
                  step={0.05}
                  value={speed}
                  onChange={(e) =>
                    handleSpeedChange(parseFloat(e.target.value))
                  }
                  aria-valuetext={`${speed.toFixed(2)} times`}
                  className="w-28"
                />
                <span className="w-11 text-(--ink) tabular-nums">
                  {speed.toFixed(2)}×
                </span>
              </label>
              <span className="tabular-nums">
                {text.length.toLocaleString()} / {MAX_CHARS.toLocaleString()}
              </span>
            </div>
          </div>

          {isActive && (
            <div className="flex flex-col gap-3" aria-live="polite">
              <div className="h-[3px] overflow-hidden rounded bg-(--line)">
                <div
                  className="h-full bg-(--accent) transition-[width] duration-500"
                  style={{
                    width: `${(progress / Math.max(totalChunks, 1)) * 100}%`,
                  }}
                />
              </div>
              <div className="flex items-center justify-between gap-4 text-sm">
                <span className="text-(--muted)">{statusLine}</span>
                <button
                  onClick={handleStop}
                  className="text-(--ink) underline-offset-4 hover:underline"
                >
                  Stop
                </button>
              </div>
              {(status === "playing" || status === "paused") &&
                duration > 0 && (
                  <label className="flex items-center gap-3 text-xs text-(--muted) tabular-nums">
                    {formatTime(currentTime)}
                    <input
                      type="range"
                      min={0}
                      max={duration}
                      step={0.1}
                      value={currentTime}
                      onChange={(e) => handleSeek(parseFloat(e.target.value))}
                      aria-label="Position in this part"
                      className="flex-1"
                    />
                    {formatTime(duration)}
                  </label>
                )}
            </div>
          )}

          {status === "done" && (
            <div
              className="flex flex-wrap items-center gap-5 text-sm"
              role="status"
            >
              <span className="text-(--muted)">Finished reading.</span>
              <button
                onClick={handleDownload}
                disabled={downloading}
                className="rounded-full border border-(--ink)/25 px-4 py-2 text-(--ink) hover:border-(--ink) disabled:opacity-50"
              >
                {downloading ? "Preparing file…" : "Download WAV"}
              </button>
            </div>
          )}

          {status === "error" && (
            <p role="alert" className="text-sm text-(--error)">
              The voice server didn’t respond. Check your connection and press
              play again.
            </p>
          )}

          {!isActive && status !== "error" && status !== "done" && (
            <p className="text-sm text-(--muted)">
              The first listen of a session takes about two minutes while the
              voice wakes up. After that it starts in seconds.
            </p>
          )}
        </div>
      </section>

      <Compare key={voice} voice={voice} />

      {/* ── How it was made ────────────────────────────────────────────────── */}
      <section id="how" className="border-t border-(--line)">
        <div className="mx-auto max-w-6xl px-6 py-20 md:px-14 md:py-28">
          <h2 className="serif text-4xl md:text-5xl">How the voice was made</h2>
          <div className="mt-12 grid gap-10 md:grid-cols-3 md:gap-12">
            {v.steps.map((s) => (
              <div key={s.title}>
                <h3 className="text-lg font-medium text-(--ink)">{s.title}</h3>
                <p className="mt-3 leading-relaxed text-(--muted)">{s.body}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── Quote ──────────────────────────────────────────────────────────── */}
      <section className="bg-(--paper)">
        <figure className="mx-auto max-w-6xl px-6 py-20 md:px-14 md:py-28">
          <blockquote className="serif max-w-[30ch] text-[clamp(1.8rem,4vw,3rem)] leading-[1.15] italic">
            “{quote}”
          </blockquote>
          <figcaption className="mt-6 text-(--muted)">{v.name}</figcaption>
        </figure>
      </section>

      {/* ── About ──────────────────────────────────────────────────────────── */}
      <section
        id="about"
        className="mx-auto grid max-w-6xl gap-12 px-6 py-20 md:grid-cols-2 md:gap-16 md:px-14 md:py-28"
      >
        <div>
          <h2 className="serif text-3xl md:text-4xl">{v.aboutName}</h2>
          <p className="mt-5 leading-relaxed text-(--muted)">{v.aboutBio}</p>
        </div>
        <div>
          <h2 className="serif text-3xl md:text-4xl">This project</h2>
          <p className="mt-5 leading-relaxed text-(--muted)">{v.howItWorks}</p>
        </div>
      </section>

      <footer className="border-t border-(--line)">
        <div className="mx-auto flex max-w-6xl flex-wrap items-baseline justify-between gap-4 px-6 py-8 text-sm text-(--muted) md:px-14">
          <span className="serif text-xl text-(--ink)">PageSpeaks</span>
          <span>
            Voices are AI models trained on public recordings. Space plays or
            pauses; Esc stops.
          </span>
        </div>
      </footer>
    </main>
  );
}
