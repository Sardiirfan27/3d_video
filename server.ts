import "dotenv/config";
import express from "express";
import fs from "fs";
import crypto from "crypto";
import path from "path";
import { fileURLToPath } from "url";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Dedicated module-scope client for Gemini 3.8 TTS (requires v1beta).
const audioAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: "v1beta",
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

const VOICE_OPTIONS = [
  { id: "Puck", label: "Puck — Ceria & santai (Pria muda)" },
  { id: "Charon", label: "Charon — Hangat & dalam (Pria)" },
  { id: "Kore", label: "Kore — Ramah & jernih (Wanita)" },
  { id: "Fenrir", label: "Fenrir — Tegas & berenergi (Pria)" },
  { id: "Zephyr", label: "Zephyr — Lembut & ekspresif (Wanita muda)" },
] as const;

const ALLOWED_VOICES = new Set<string>(VOICE_OPTIONS.map((v) => v.id));

const ALLOWED_MODELS = new Set<string>([
  "gemini-3.8-flash-lite-tts",
  "gemini-3.8-flash-tts",
]);

const STYLE_PROMPTS: Record<string, Record<number, string>> = {
  natural: {
    0: "Natural, curious, relaxed Indonesian learner asking a question conversationally, warm friendly tone",
    1: "Warm, friendly, relaxed Indonesian tutor explaining simply, natural human pacing and gentle intonation, never robotic",
  },
  ceria: {
    0: "Cheerful, expressive, curious young Indonesian speaker asking enthusiastically",
    1: "Upbeat, enthusiastic, friendly Indonesian mentor smiling while teaching, lively natural intonation",
  },
  tenang: {
    0: "Calm, gentle, thoughtful Indonesian speaker asking a polite question",
    1: "Calm, soothing, reassuring Indonesian teacher speaking steadily and warmly at a comfortable pace",
  },
  tutor: {
    0: "Clear, polite, attentive Indonesian student asking for explanation",
    1: "Crisp, articulate, encouraging Indonesian educator giving a clear step-by-step lesson with natural pauses",
  },
};

interface WavTiming {
  dur: number;
  lead: number;
  tail: number;
  segs: [number, number][];
  cdf: number[];
}

const MAX_CACHE_ITEMS = 90;
const TTS_CACHE_DIR = path.resolve(__dirname, ".tts-cache");
const QUOTA_STATE_FILE = path.join(TTS_CACHE_DIR, "_quota.json");
const ttsCache = new Map<string, { wav: Buffer; timing: WavTiming }>();
const inflightTts = new Map<string, Promise<{ wav: Buffer; timing: WavTiming; modelUsed: string }>>();
const modelCooldown = new Map<string, { until: number; label: string }>();

function ensureCacheDir() {
  try {
    if (!fs.existsSync(TTS_CACHE_DIR)) fs.mkdirSync(TTS_CACHE_DIR, { recursive: true });
  } catch {
    // Ignore read-only filesystem errors
  }
}

function loadQuotaState() {
  try {
    if (!fs.existsSync(QUOTA_STATE_FILE)) return;
    const raw = JSON.parse(fs.readFileSync(QUOTA_STATE_FILE, "utf8")) as Record<string, { until?: number; label?: string }>;
    const now = Date.now();
    for (const [m, info] of Object.entries(raw || {})) {
      if (info && typeof info.until === "number" && info.until > now) {
        modelCooldown.set(m, { until: info.until, label: String(info.label || "") });
      }
    }
  } catch {
    // Ignore corrupted quota file
  }
}

function saveQuotaState() {
  try {
    ensureCacheDir();
    const out: Record<string, { until: number; label: string }> = {};
    const now = Date.now();
    for (const [m, info] of modelCooldown.entries()) {
      if (info.until > now) out[m] = info;
    }
    fs.writeFileSync(QUOTA_STATE_FILE, JSON.stringify(out));
  } catch {
    // Ignore write failures
  }
}

loadQuotaState();

function diskHash(key: string): string {
  return crypto.createHash("sha256").update(key).digest("hex").slice(0, 32);
}

function readDiskCache(key: string): { wav: Buffer; timing: WavTiming } | null {
  try {
    const h = diskHash(key);
    const wavPath = path.join(TTS_CACHE_DIR, `${h}.wav`);
    const metaPath = path.join(TTS_CACHE_DIR, `${h}.json`);
    if (!fs.existsSync(wavPath) || !fs.existsSync(metaPath)) return null;
    const wav = fs.readFileSync(wavPath);
    const timing = JSON.parse(fs.readFileSync(metaPath, "utf8")) as WavTiming;
    if (!wav.length || !timing || !Array.isArray(timing.segs)) return null;
    return { wav, timing };
  } catch {
    return null;
  }
}

function writeDiskCache(key: string, entry: { wav: Buffer; timing: WavTiming }) {
  try {
    ensureCacheDir();
    const h = diskHash(key);
    fs.writeFileSync(path.join(TTS_CACHE_DIR, `${h}.wav`), entry.wav);
    fs.writeFileSync(path.join(TTS_CACHE_DIR, `${h}.json`), JSON.stringify(entry.timing));
  } catch {
    // Ignore write failures
  }
}

function isDailyQuotaError(msg: string): boolean {
  return /per day|daily|requests per day|retry in\s+\d+h/i.test(msg);
}

function parseRetryInfo(msg: string): { ms: number; label: string } {
  const m = msg.match(/retry in\s+(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?/i);
  if (m && (m[1] || m[2] || m[3])) {
    const h = Number(m[1] || 0);
    const min = Number(m[2] || 0);
    const s = Number(m[3] || 0);
    const ms = Math.max(60_000, ((h * 3600) + (min * 60) + s) * 1000);
    const parts: string[] = [];
    if (h) parts.push(`${h} jam`);
    if (min) parts.push(`${min} mnt`);
    if (!h && s) parts.push(`${s} dtk`);
    return { ms, label: parts.join(" ") || "beberapa saat" };
  }
  return { ms: 30 * 60_000, label: "beberapa saat" };
}

function getCooldownLabel(model: string): string | null {
  const info = modelCooldown.get(model);
  if (!info) return null;
  const rem = info.until - Date.now();
  if (rem <= 0) {
    modelCooldown.delete(model);
    return null;
  }
  const h = Math.floor(rem / 3_600_000);
  const min = Math.floor((rem % 3_600_000) / 60_000);
  if (h > 0) return `${h} jam ${min} mnt`;
  if (min > 0) return `${min} mnt`;
  return "kurang dari 1 mnt";
}

// Analisis waveform PCM 16-bit setara ffmpeg silencedetect=n=-34dB:d=0.12 (<1ms tanpa file temp)
function analyzeWavTiming(wav: Buffer): WavTiming {
  if (wav.length < 44 || wav.toString("ascii", 0, 4) !== "RIFF") {
    return { dur: 0, lead: 0, tail: 0, segs: [], cdf: [] };
  }
  const channels = wav.readUInt16LE(22) || 1;
  const sampleRate = wav.readUInt32LE(24) || 24000;
  const bitsPerSample = wav.readUInt16LE(34) || 16;
  const bytesPerSample = Math.max(1, bitsPerSample / 8);

  // Locate actual 'data' chunk safely
  let offset = 12;
  let dataStart = 44;
  let dataSize = wav.length - 44;
  while (offset + 8 <= wav.length) {
    const id = wav.toString("ascii", offset, offset + 4);
    const sz = wav.readUInt32LE(offset + 4);
    if (id === "data") {
      dataStart = offset + 8;
      dataSize = Math.min(sz, wav.length - dataStart);
      break;
    }
    offset += 8 + sz + (sz % 2);
  }

  const frameSamples = Math.max(1, Math.floor(sampleRate * 0.01)); // 10ms frame
  const totalSamples = Math.floor(dataSize / (bytesPerSample * channels));
  const dur = totalSamples / sampleRate;
  if (dur <= 0 || bitsPerSample !== 16) {
    return { dur: +dur.toFixed(3), lead: 0, tail: +dur.toFixed(3), segs: [[0, +dur.toFixed(3)]], cdf: [0, 1000] };
  }

  const numFrames = Math.ceil(totalSamples / frameSamples);
  const rms = new Float32Array(numFrames);
  let maxRms = 1e-6;
  for (let f = 0; f < numFrames; f++) {
    const s0 = f * frameSamples;
    const s1 = Math.min(totalSamples, s0 + frameSamples);
    let sumSq = 0;
    let cnt = 0;
    for (let s = s0; s < s1; s++) {
      const pos = dataStart + s * channels * 2;
      if (pos + 2 > wav.length) break;
      const v = wav.readInt16LE(pos) / 32768;
      sumSq += v * v;
      cnt++;
    }
    const r = cnt > 0 ? Math.sqrt(sumSq / cnt) : 0;
    rms[f] = r;
    if (r > maxRms) maxRms = r;
  }

  // -34dB threshold (~0.02), adapt gently to clip loudness
  const thresh = Math.max(0.012, Math.min(0.032, maxRms * 0.105));
  const minSilFrames = 12; // 120ms silence gap
  const minVoiceFrames = 6; // 60ms minimum voiced island

  const silences: [number, number][] = [];
  let inSil = false;
  let silStart = 0;
  for (let f = 0; f < numFrames; f++) {
    const silent = rms[f] < thresh;
    if (silent && !inSil) {
      inSil = true;
      silStart = f;
    } else if (!silent && inSil) {
      inSil = false;
      if (f - silStart >= minSilFrames) {
        silences.push([silStart * 0.01, f * 0.01]);
      }
    }
  }
  if (inSil && numFrames - silStart >= minSilFrames) {
    silences.push([silStart * 0.01, dur]);
  }

  const segs: [number, number][] = [];
  let cursor = 0;
  for (const [ss, se] of silences) {
    if (ss - cursor >= minVoiceFrames * 0.01) {
      segs.push([+cursor.toFixed(3), +ss.toFixed(3)]);
    }
    cursor = Math.max(cursor, se);
  }
  if (dur - cursor >= minVoiceFrames * 0.01) {
    segs.push([+cursor.toFixed(3), +dur.toFixed(3)]);
  }
  if (!segs.length) segs.push([0, +dur.toFixed(3)]);

  // 64-bin normalized cumulative speech energy envelope (0..1000)
  const bins = 64;
  const cdf: number[] = [];
  let cum = 0;
  const totalE = rms.reduce((a, b) => a + (b >= thresh ? b : b * 0.08), 0) || 1;
  for (let i = 0; i < bins; i++) {
    const f0 = Math.floor((i / bins) * numFrames);
    const f1 = Math.floor(((i + 1) / bins) * numFrames);
    for (let f = f0; f < f1; f++) {
      cum += rms[f] >= thresh ? rms[f] : rms[f] * 0.08;
    }
    cdf.push(Math.round((cum / totalE) * 1000));
  }

  return {
    dur: +dur.toFixed(3),
    lead: segs[0][0],
    tail: segs[segs.length - 1][1],
    segs,
    cdf,
  };
}

function encodeTimingHeader(t: WavTiming): string {
  return Buffer.from(JSON.stringify(t)).toString("base64url");
}

function setCache(key: string, entry: { wav: Buffer; timing: WavTiming }) {
  if (ttsCache.has(key)) {
    ttsCache.delete(key);
  } else if (ttsCache.size >= MAX_CACHE_ITEMS) {
    const oldest = ttsCache.keys().next().value;
    if (oldest) ttsCache.delete(oldest);
  }
  ttsCache.set(key, entry);
}

// Antrean serial ringan agar prefetch tidak menabrak limit 429 pada tier gratis
let ttsQueue: Promise<unknown> = Promise.resolve();
let lastUpstreamAt = 0;
function enqueueUpstream<T>(fn: () => Promise<T>): Promise<T> {
  const next = ttsQueue.then(async () => {
    const gap = Date.now() - lastUpstreamAt;
    if (gap < 650) await sleep(650 - gap);
    lastUpstreamAt = Date.now();
    return fn();
  });
  ttsQueue = next.catch(() => {});
  return next;
}

function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function extractStatus(err: unknown): number {
  if (typeof err === "object" && err !== null) {
    const e = err as { status?: number; code?: number; statusCode?: number };
    const candidate = e.status ?? e.statusCode ?? e.code;
    if (typeof candidate === "number" && candidate >= 400 && candidate < 600) {
      return candidate;
    }
  }
  const msg = err instanceof Error ? err.message : String(err);
  if (/429|RESOURCE_EXHAUSTED/i.test(msg)) return 429;
  if (/403|PERMISSION_DENIED/i.test(msg)) return 403;
  if (/404|NOT_FOUND/i.test(msg)) return 404;
  if (/400|INVALID_ARGUMENT|API_KEY_INVALID/i.test(msg)) return 400;
  return 500;
}

async function synthesizeWav(params: {
  text: string;
  voice: string;
  model: string;
  styleKey: string;
  speakerRole: number;
}): Promise<{ wav: Buffer; timing: WavTiming }> {
  const stylePrompt =
    STYLE_PROMPTS[params.styleKey]?.[params.speakerRole] ??
    STYLE_PROMPTS.natural[1];

  return enqueueUpstream(async () => {
    let lastErr: unknown;
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const interaction = await audioAi.interactions.create({
          model: params.model,
          input: [
            {
              type: "text",
              text: params.text,
              annotations: [
                {
                  type: "speech_metadata",
                  style: stylePrompt,
                },
              ],
            },
          ],
          response_format: { type: "audio" },
          generation_config: {
            speech_config: [
              {
                language: "id-ID",
                voice: params.voice,
              },
            ],
          },
          store: false,
        });

        const audio = interaction.output_audio;
        if (!audio?.data) {
          throw new Error("Respons audio dari Gemini TTS kosong.");
        }
        const wav = Buffer.from(audio.data, "base64");
        return { wav, timing: analyzeWavTiming(wav) };
      } catch (err) {
        lastErr = err;
        const st = extractStatus(err);
        const msg = err instanceof Error ? err.message : String(err);
        // Jangan ulangi jika kuota harian sudah habis (langsung catat cooldown)
        if (st === 429 && isDailyQuotaError(msg)) {
          const retry = parseRetryInfo(msg);
          modelCooldown.set(params.model, { until: Date.now() + retry.ms, label: retry.label });
          saveQuotaState();
          break;
        }
        if (attempt === 0 && (st >= 500 || st === 429)) {
          await sleep(st === 429 ? 1200 : 350);
          continue;
        }
        break;
      }
    }
    throw lastErr;
  });
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "32kb" }));

  app.get("/api/tts/voices", (_req, res) => {
    const modelList = [
      { id: "gemini-3.8-flash-lite-tts", label: "Flash Lite (Cepat & Hemat)" },
      { id: "gemini-3.8-flash-tts", label: "Flash (Ekspresif & Hangat)" },
    ].map((m) => ({ ...m, cooldown: getCooldownLabel(m.id) }));
    const availableModels = modelList.filter((m) => !m.cooldown).map((m) => m.id);
    const firstWait = modelList.find((m) => m.cooldown)?.cooldown || "";
    res.json({
      configured: Boolean(process.env.GEMINI_API_KEY),
      voices: VOICE_OPTIONS,
      models: modelList,
      availableModels,
      quotaLimited: availableModels.length === 0,
      retryIn: availableModels.length === 0 ? firstWait : "",
      styles: [
        { id: "natural", label: "Santai & Natural" },
        { id: "ceria", label: "Ceria & Antusias" },
        { id: "tenang", label: "Tenang & Kalem" },
        { id: "tutor", label: "Guru Jelas" },
      ],
    });
  });

  app.post("/api/tts", async (req, res) => {
    if (!process.env.GEMINI_API_KEY) {
      res.status(503).json({
        error: "GEMINI_API_KEY belum tersedia di server.",
        code: "MISSING_API_KEY",
      });
      return;
    }

    const body = req.body as Record<string, unknown> | null;
    const rawText = typeof body?.text === "string" ? body.text.trim() : "";
    if (!rawText) {
      res.status(400).json({ error: "Teks suara tidak boleh kosong." });
      return;
    }
    if (rawText.length > 600) {
      res.status(400).json({ error: "Teks suara maksimal 600 karakter." });
      return;
    }

    const requestedVoice = typeof body?.voice === "string" ? body.voice : "Kore";
    const voice = ALLOWED_VOICES.has(requestedVoice) ? requestedVoice : "Kore";

    const requestedModel =
      typeof body?.model === "string" ? body.model : "gemini-3.8-flash-lite-tts";
    const model = ALLOWED_MODELS.has(requestedModel)
      ? requestedModel
      : "gemini-3.8-flash-lite-tts";
    const altModel =
      model === "gemini-3.8-flash-lite-tts"
        ? "gemini-3.8-flash-tts"
        : "gemini-3.8-flash-lite-tts";

    const requestedStyle =
      typeof body?.style === "string" ? body.style : "natural";
    const styleKey = requestedStyle in STYLE_PROMPTS ? requestedStyle : "natural";

    const speakerRole = body?.speaker === 0 ? 0 : 1;

    // 1. Cek cache memori & cache disk untuk model utama maupun cadangan
    const makeKey = (m: string) => `${m}|${voice}|${styleKey}|${speakerRole}|${rawText}`;
    for (const m of [model, altModel]) {
      const ck = makeKey(m);
      let entry = ttsCache.get(ck) ?? null;
      if (!entry) {
        entry = readDiskCache(ck);
        if (entry) setCache(ck, entry);
      }
      if (entry) {
        setCache(ck, entry);
        res.setHeader("Content-Type", "audio/wav");
        res.setHeader("X-TTS-Cache", "HIT");
        res.setHeader("X-TTS-Model", m);
        res.setHeader("X-TTS-Timing", encodeTimingHeader(entry.timing));
        res.setHeader("Access-Control-Expose-Headers", "X-TTS-Cache, X-TTS-Timing, X-TTS-Model");
        res.setHeader("Cache-Control", "private, max-age=3600");
        res.send(entry.wav);
        return;
      }
    }

    // 2. Pilih model yang tidak sedang cooldown kuota harian
    const candidates = [model, altModel].filter((m) => !getCooldownLabel(m));
    if (!candidates.length) {
      const waitLabel = getCooldownLabel(model) || getCooldownLabel(altModel) || "beberapa saat";
      res.status(429).json({
        error: `Kuota harian suara AI sedang habis (reset ~${waitLabel}). Otomatis beralih ke Suara Browser.`,
        code: "QUOTA_EXCEEDED",
        retryIn: waitLabel,
        fallback: "browser",
        status: 429,
      });
      return;
    }

    const reqKey = makeKey(model);
    try {
      let pending = inflightTts.get(reqKey);
      if (!pending) {
        pending = (async () => {
          let lastErr: unknown;
          for (const candidate of candidates) {
            try {
              const out = await synthesizeWav({
                text: rawText,
                voice,
                model: candidate,
                styleKey,
                speakerRole,
              });
              const ck = makeKey(candidate);
              setCache(ck, out);
              writeDiskCache(ck, out);
              return { ...out, modelUsed: candidate };
            } catch (err) {
              lastErr = err;
              const st = extractStatus(err);
              const msg = err instanceof Error ? err.message : String(err);
              // Hanya lanjut ke model cadangan bila error 429 kuota atau 404 model
              if (st !== 429 && st !== 404) throw err;
              console.warn(`[/api/tts] model ${candidate} unavailable (${st}):`, msg.slice(0, 160));
            }
          }
          throw lastErr;
        })();
        inflightTts.set(reqKey, pending);
      }

      const result = await pending;
      res.setHeader("Content-Type", "audio/wav");
      res.setHeader("X-TTS-Cache", "MISS");
      res.setHeader("X-TTS-Model", result.modelUsed);
      res.setHeader("X-TTS-Timing", encodeTimingHeader(result.timing));
      res.setHeader("Access-Control-Expose-Headers", "X-TTS-Cache, X-TTS-Timing, X-TTS-Model");
      res.setHeader("Cache-Control", "private, max-age=3600");
      res.send(result.wav);
    } catch (err) {
      const status = extractStatus(err);
      const rawMsg = err instanceof Error ? err.message : "Gagal membuat audio.";
      const daily = status === 429 && isDailyQuotaError(rawMsg);
      if (!daily) {
        console.warn("[/api/tts] failed:", status, rawMsg.slice(0, 200));
      }

      let userMessage = "Gagal menghasilkan suara AI. Otomatis beralih ke Suara Browser.";
      let code = "TTS_ERROR";
      let retryIn = "";
      if (status === 429) {
        retryIn = parseRetryInfo(rawMsg).label;
        code = daily ? "QUOTA_EXCEEDED" : "RATE_LIMITED";
        userMessage = daily
          ? `Kuota harian suara AI habis (reset ~${retryIn}). Otomatis beralih ke Suara Browser.`
          : "Kuota suara AI sementara sibuk (429). Otomatis beralih ke Suara Browser.";
      } else if (status === 403 || (status === 400 && /API_KEY/i.test(rawMsg))) {
        code = "AUTH_ERROR";
        userMessage = "Akses API suara AI ditolak. Periksa API key di Settings > Secrets.";
      }

      res.status(status).json({
        error: userMessage,
        code,
        retryIn,
        fallback: status === 429 ? "browser" : undefined,
        status,
      });
    } finally {
      inflightTts.delete(reqKey);
    }
  });

  if (process.env.NODE_ENV === "production") {
    const distPath = path.resolve(__dirname, "dist");
    app.use(express.static(distPath));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  const PORT = 3000;
  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
