// Thin API client — talks to the FastAPI service on the same origin.
export interface AudioMeta {
  id: string; name: string; display_name?: string; format: string;
  sample_rate: number; channels: number; frames: number;
  duration_s: number; size_bytes: number; path?: string; owned?: boolean;
}
export interface DetectedEvent {
  start_s: number; end_s: number; label: string; what: string;
  confidence: number; confidence_pct: number; peak_freq_hz: number;
  explanation?: string;
}
export interface SpectrogramPayload {
  start_s: number; end_s: number; total_duration_s: number;
  resolution_mode: "overview" | "detail";
  freqs_hz: number[]; times_s: number[]; vmin: number; vmax: number;
  matrix: number[][];
  // legacy aliases (kept for older consumers)
  start: number; end: number; sample_rate: number; analysis_rate: number;
  axis: "mel" | "stft"; fft: number; mode: string; shape: number[];
  z: number[][]; gradcam?: number[][];
}
export interface AudioHealth {
  sample_rate: number; nyquist_hz: number; duration_s: number; rms: number; peak: number;
  dc_offset: number; clipping_pct: number; snr_db: number; spectral_flatness: number;
  bandwidth_hz: number; warnings: string[]; ok: boolean; audio_id?: string;
}
export interface Contour {
  points: [number, number][]; n_points: number; f0_median_hz: number | null;
  f_min_hz: number | null; f_max_hz: number | null; duration_s: number; sweep_hz: number;
  audio_id?: string; start_s?: number;
}
export interface ReviewRec {
  event_index?: number; start_s?: number; end_s?: number; label?: string;
  verdict: string; note?: string; reviewer?: string; ts?: number;
}
export async function fetchHealth(id: string): Promise<AudioHealth> {
  const r = await fetch(`/api/audio/${id}/health`);
  if (!r.ok) throw new Error(`Health failed (${r.status})`);
  return r.json();
}
export async function fetchContour(id: string, start: number, end: number): Promise<Contour> {
  const r = await fetch(`/api/audio/${id}/contour?start=${start}&end=${end}`);
  if (!r.ok) throw new Error(`Contour failed (${r.status})`);
  return r.json();
}
export async function verifyEvent(id: string, body: Record<string, unknown>): Promise<{ ok: boolean; n_reviews: number }> {
  const r = await fetch(`/api/audio/${id}/verify`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Verify failed (${r.status})`);
  return r.json();
}
export async function fetchReviews(id: string): Promise<{ reviews: ReviewRec[]; confirmed: number; rejected: number }> {
  const r = await fetch(`/api/audio/${id}/reviews`);
  if (!r.ok) throw new Error(`Reviews failed (${r.status})`);
  return r.json();
}
export async function adaptModel(id: string): Promise<Record<string, unknown>> {
  const r = await fetch(`/api/audio/${id}/adapt`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Adapt failed (${r.status})`);
  return r.json();
}
export interface ClassifyResult {
  label: string; confidence: number; peak_freq_hz?: number;
  bandwidth_hz?: number; probs: Record<string, number>;
  model: string; abstained: boolean;
}

// ---- upload with real byte-level progress (XMLHttpRequest) + cancel
export function uploadWithProgress(
  file: File,
  onProgress: (loaded: number, total: number) => void,
): { promise: Promise<AudioMeta>; cancel: () => void } {
  const xhr = new XMLHttpRequest();
  const promise = new Promise<AudioMeta>((resolve, reject) => {
    xhr.open("POST", "/api/audio/upload");
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(e.loaded, e.total);
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try { resolve(JSON.parse(xhr.responseText)); } catch { reject(new Error("Bad server response")); }
      } else {
        let msg = `Upload failed (${xhr.status})`;
        try { msg = JSON.parse(xhr.responseText).detail || msg; } catch { /* keep default */ }
        reject(new Error(msg));
      }
    };
    xhr.onerror = () => reject(new Error("Upload failed — network error"));
    xhr.onabort = () => reject(new Error("Upload cancelled"));
    const fd = new FormData();
    fd.append("file", file);
    xhr.send(fd);
  });
  return { promise, cancel: () => xhr.abort() };
}

export async function openLocal(path: string): Promise<AudioMeta> {
  const r = await fetch("/api/audio/open-local", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Open failed (${r.status})`);
  return r.json();
}

export async function deleteAudio(id: string): Promise<void> {
  try { await fetch(`/api/audio/${id}`, { method: "DELETE" }); } catch { /* best effort */ }
}

export async function fetchSpectrogram(
  id: string, qs: Record<string, string | number | boolean>, signal?: AbortSignal,
): Promise<SpectrogramPayload> {
  const p = new URLSearchParams(Object.entries(qs).map(([k, v]) => [k, String(v)]));
  const r = await fetch(`/api/audio/${id}/spectrogram?${p}`, { signal });
  if (!r.ok) throw new Error(`Spectrogram failed (${r.status})`);
  return r.json();
}

export interface BasinSummary {
  id: string; name: string; n_species: number; species: string[];
}
export async function fetchBasins(): Promise<BasinSummary[]> {
  const r = await fetch("/api/basins");
  if (!r.ok) return [];
  const d = await r.json();
  return d.basins ?? [];
}
export async function fetchSystemHealth(): Promise<Record<string, any> | null> {
  const r = await fetch("/api/health");
  if (!r.ok) return null;
  return r.json();
}
export async function classifyWindow(
  id: string, start: number, end: number, model: string, basin?: string,
): Promise<ClassifyResult> {
  const p = new URLSearchParams({ start: String(start), end: String(end), model });
  if (basin) p.set("basin", basin);
  const r = await fetch(`/api/audio/${id}/classify?${p}`);
  if (!r.ok) throw new Error(`Classify failed (${r.status})`);
  return r.json();
}

export function clipUrl(id: string, qs: Record<string, string | number>): string {
  const p = new URLSearchParams(Object.entries(qs).map(([k, v]) => [k, String(v)]));
  return `/api/audio/${id}/clip?${p}`;
}

export function streamUrl(id: string, qs: Record<string, string | number>): string {
  const p = new URLSearchParams(Object.entries(qs).map(([k, v]) => [k, String(v)]));
  return `/api/audio/${id}/stream?${p}`;
}

export function ravenUrl(id: string, jobId: string | null): string {
  return `/api/audio/${id}/raven${jobId ? `?job_id=${jobId}` : ""}`;
}

export function segmentsZipUrl(
  id: string,
  opts: { jobId?: string | null; verifiedOnly?: boolean; minConf?: number; bpLow?: number; bpHigh?: number } = {},
): string {
  const p = new URLSearchParams();
  if (opts.jobId) p.set("job_id", opts.jobId);
  if (opts.verifiedOnly) p.set("verified_only", "true");
  if (opts.minConf !== undefined) p.set("min_conf", String(opts.minConf));
  if (opts.bpLow !== undefined) p.set("bp_low", String(opts.bpLow));
  if (opts.bpHigh !== undefined) p.set("bp_high", String(opts.bpHigh));
  const qs = p.toString();
  return `/api/audio/${id}/segments.zip${qs ? `?${qs}` : ""}`;
}

// SSE scan: streams progress + events as the server walks the file.
export function scanAudio(
  id: string,
  onEvent: (e: DetectedEvent) => void,
  onProgress: (scanned_s: number, eventsFound: number) => void,
  onDone: (events: DetectedEvent[], overview: number[][]) => void,
  onError: (msg: string) => void,
  onCancelled?: (scanned_s: number) => void,
): () => void {
  let closed = false;
  (async () => {
    try {
      const start = await fetch(`/api/audio/${id}/scan`, { method: "POST" });
      if (!start.ok) throw new Error(`Scan start failed (${start.status})`);
      const { job_id } = await start.json();
      onJobStarted?.(job_id);
      const resp = await fetch(`/api/jobs/${job_id}/events`);
      if (!resp.body) throw new Error("No event stream");
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (!closed) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n\n");
        buf = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.startsWith("data:")) continue;
          const msg = JSON.parse(line.slice(5).trim());
          if (msg.type === "event") onEvent(msg.event);
          else if (msg.type === "progress") onProgress(msg.scanned_s, msg.events_found);
          else if (msg.type === "done") onDone(msg.events, msg.overview);
          else if (msg.type === "cancelled") onCancelled?.(msg.scanned_s ?? 0);
          else if (msg.type === "error") onError(msg.message);
        }
      }
    } catch (e) {
      if (!closed) onError(String(e));
    }
  })();
  return () => { closed = true; };
}

// set by ListenDetect so Cancel Scan can address the server job
let onJobStarted: ((jobId: string) => void) | null = null;
export function setScanJobListener(fn: ((jobId: string) => void) | null) { onJobStarted = fn; }

export async function cancelJob(jobId: string): Promise<void> {
  try { await fetch(`/api/jobs/${jobId}/cancel`, { method: "POST" }); } catch { /* best effort */ }
}

export async function resetModel(): Promise<void> {
  const r = await fetch("/api/train/reset", { method: "POST" });
  if (!r.ok) throw new Error(`Reset failed (${r.status})`);
}

export async function trainSimple(dataDir: string, onProgress: (pct: number, step: string) => void): Promise<{ accuracy: number; classes: string[]; n_train: number }> {
  const start = await fetch("/api/train/simple", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ data_dir: dataDir }),
  });
  if (!start.ok) throw new Error(`Train start failed (${start.status})`);
  const { job_id } = await start.json();
  const resp = await fetch(`/api/jobs/${job_id}/events`);
  if (!resp.body) throw new Error("No train stream");
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  return new Promise((resolve, reject) => {
    (async () => {
      try {
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split("\n\n");
          buf = lines.pop() ?? "";
          for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const msg = JSON.parse(line.slice(5).trim());
            if (msg.type === "progress") onProgress(msg.pct ?? 50, msg.step ?? "");
            else if (msg.type === "done") { resolve(msg.result); return; }
            else if (msg.type === "error") { reject(new Error(msg.message)); return; }
          }
        }
        reject(new Error("train stream ended early"));
      } catch (e) { reject(e); }
    })();
  });
}

// ---- formatting
const pad2 = (n: number) => String(n).padStart(2, "0");

/** Adaptive axis clock: MM:SS.d under 15s spans, MM:SS normally, HH:MM:SS for >1h files/spans. */
export function fmtClock(t: number, span = 60, total = 0): string {
  t = Math.max(0, t);
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t - Math.floor(t / 60) * 60;
  if (span < 15) {
    const base = `${pad2(m)}:${pad2(Math.floor(s))}.${Math.floor((s % 1) * 10)}`;
    return h > 0 ? `${h}:${base}` : base;
  }
  if (total > 3600 || span > 3600) return `${h}:${pad2(m)}:${pad2(Math.floor(s))}`;
  return `${pad2(m)}:${pad2(Math.floor(s))}`;
}

/** Duration like 29:00 or 1:05:22 */
export function fmtDur(t: number): string {
  return fmtClock(t, 9999, t);
}

/** 00:00.0 style (legacy helper for small readouts) */
export const fmtTime = (s: number) => {
  const m = Math.floor(s / 60), sec = s - m * 60;
  return `${pad2(m)}:${sec < 10 ? "0" : ""}${sec.toFixed(1)}`;
};

export function fmtBytes(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let v = n, i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return `${v >= 100 ? Math.round(v) : v.toFixed(1)} ${units[i]}`;
}

export const PLAIN: Record<string, [string, string]> = {
  whistle: ["Dolphin Whistle", "Strong narrow tone — a bottlenose communication whistle."],
  click: ["Dolphin Click", "Very short broadband pulse — echolocation."],
  burst_pulse: ["Burst Pulse", "Rapid pulse burst — a social, squeaky call."],
  ambient_noise: ["Ocean Noise", "Background sound with no clear dolphin call."],
  ocean_noise: ["Ocean Noise", "Background sound with no clear dolphin call."],
};
