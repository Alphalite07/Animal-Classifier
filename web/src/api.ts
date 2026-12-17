// Thin API client — talks to the FastAPI service on the same origin, OR runs
// 100% client-side in static GitHub Pages mode (VITE_DEMO_MODE === "static").
import {
  addBrowserReview,
  buildAudacityText,
  buildClipBlob,
  buildRavenText,
  classifyBrowserWindow,
  computeAudioHealth,
  computeContour,
  computeSpectrogram,
  decodeLocalAudioFile,
  deleteBrowserAudio,
  listBrowserReviews,
  scanBrowserAudio,
  synthesizePreset,
} from "./demo/browserAudioEngine";

import {
  DEMO_ETHOGRAM_CSV,
  buildBrowserPassport,
  compareBrowserPassports,
  computeBrowserPodIntelligence,
  groundBrowserEthogram,
  listBrowserCatalog,
  resynthesizeBrowserContour,
  saveBrowserCatalogVoice,
  synthesizePodDialogue,
} from "./demo/browserPodIntelligence";

export { DEMO_ETHOGRAM_CSV, resynthesizeBrowserContour };

export const IS_STATIC_DEMO = import.meta.env.VITE_DEMO_MODE === "static";
export { buildAudacityText, buildClipBlob, buildRavenText };

export interface PodVoiceCatalogEntry {
  id: string; name: string; template_contour: number[]; notes?: string; source_audio?: string; updated_at?: string;
}
export interface PodIntelligencePayload {
  version: string;
  audio_id?: string;
  duration_s: number;
  n_events: number;
  summary: string;
  scope_note: string;
  repertoire_counts: Record<string, number>;
  events: any[];
  sigid: {
    voices: {
      voice_id: string; status: string; is_sigid: boolean; count: number;
      mean_similarity: number; event_ids: string[]; timestamps_s: number[];
      template_contour: number[]; catalog_match: string | null;
    }[];
    subvariants: any[];
    n_whistles_analyzed: number;
    n_signature_candidates: number;
    min_pod_size: number;
    citation: string;
  };
  conversations: {
    exchanges: any[];
    n_exchanges: number;
    vocal_copies: any[];
    n_vocal_copies: number;
    permutation_test: {
      observed_exchanges: number; null_mean: number; null_std: number;
      z_score: number; p_value: number; n_permutations: number;
      significant_005: boolean; note: string;
    };
    graph: {
      nodes: { id: string; label: string; count: number; in_degree: number; out_degree: number; degree_centrality: number }[];
      edges: { source: string; target: string; count: number; mean_latency_s: number; vocal_copies: number }[];
      n_nodes: number; n_edges: number; reciprocity_index: number; density: number;
    };
    transcript: {
      event_id: string; start_s: number; end_s: number; voice_id: string;
      call_type: string; plain_name: string; confidence: number;
      reply_latency_s: number | null; is_vocal_copy: boolean;
      evidence: string; literature_cue: string; citation: string; scope_note: string;
    }[];
    citation: string;
  };
  syntax: {
    sequence: string[]; vocab: string[]; n_tokens: number; n_types: number;
    h1_bits: number; h2_bits: number; max_entropy_bits: number; redundancy: number;
    markov: { labels: string[]; matrix: number[][] };
    motifs: any[];
    zipf: { ranks: number[]; counts: number[]; labels: string[]; slope: number };
    zipf_brevity?: { n_types: number; spearman_rho: number | null; p_value: number | null; supports_brevity: boolean; note: string };
    menzerath_altmann?: { n_bouts: number; spearman_rho: number | null; p_value: number | null; power_slope: number | null; note: string };
    mi_decay?: {
      lags: number[]; mi_corrected_bits: number[];
      fits: { exponential: { r2: number; aic: number | null; pred: number[] }; power_law: { r2: number; aic: number | null; pred: number[] }; preferred_model: string };
      sample_size_warning: string | null;
    };
    citation: string;
  };
  atlas: {
    event_id: string; x: number; y: number; start_s: number; end_s: number;
    voice_id: string; call_type: string; plain_name: string; f_peak_hz: number; novelty_score: number;
  }[];
  novel_calls: {
    event_id: string; start_s: number; end_s: number; voice_id: string; plain_name: string; novelty_score: number;
  }[];
  atlas_explained_variance: number[];
  context: {
    window_s: number; primary_context: string;
    segments: { start_s: number; end_s: number; state: string; n_events: number; rationale: string }[];
    state_durations_s: Record<string, number>; scope_note: string;
  };
}

export async function fetchPodIntelligence(id: string, refresh = false): Promise<PodIntelligencePayload> {
  if (IS_STATIC_DEMO) return computeBrowserPodIntelligence(id);
  const r = await fetch(`/api/audio/${id}/pod-intelligence${refresh ? "?refresh=true" : ""}`);
  if (!r.ok) throw new Error(`Pod intelligence failed (${r.status})`);
  return r.json();
}
export async function fetchPodCatalog(): Promise<PodVoiceCatalogEntry[]> {
  if (IS_STATIC_DEMO) return listBrowserCatalog();
  const r = await fetch("/api/pod/catalog");
  if (!r.ok) return [];
  const d = await r.json();
  return d.voices ?? [];
}
export async function savePodVoice(body: {
  name: string; template_contour: number[]; notes?: string; source_audio?: string; id?: string;
}): Promise<PodVoiceCatalogEntry> {
  if (IS_STATIC_DEMO) return saveBrowserCatalogVoice(body);
  const r = await fetch("/api/pod/catalog", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Save voice failed (${r.status})`);
  const d = await r.json();
  return d.voice;
}
export function graphmlUrl(id: string): string {
  return `/api/audio/${id}/social.graphml`;
}
export function ravenV2Url(id: string): string {
  return `/api/audio/${id}/raven-v2`;
}
export function resynthesizeUrl(id: string, start: number, end: number): string {
  return `/api/audio/${id}/resynthesize?start=${start}&end=${end}`;
}
export async function runEthogramGrounding(
  id: string,
  body: { csv?: string; preset?: string },
  intel?: PodIntelligencePayload | null,
): Promise<Record<string, any>> {
  if (IS_STATIC_DEMO && intel) {
    return groundBrowserEthogram(intel, body.preset === "demo" ? DEMO_ETHOGRAM_CSV : (body.csv ?? ""));
  }
  const r = await fetch(`/api/audio/${id}/ethogram`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Ethogram failed (${r.status})`);
  return r.json();
}
export async function fetchPodPassport(id: string, intel?: PodIntelligencePayload | null, name = "recording"): Promise<Record<string, any>> {
  if (IS_STATIC_DEMO && intel) return buildBrowserPassport(intel, name);
  const r = await fetch(`/api/audio/${id}/passport`);
  if (!r.ok) throw new Error(`Passport failed (${r.status})`);
  return r.json();
}
export async function comparePodPassports(passports: Record<string, any>[]): Promise<Record<string, any>> {
  if (IS_STATIC_DEMO) return compareBrowserPassports(passports);
  const r = await fetch("/api/passports/compare", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ passports }),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Compare failed (${r.status})`);
  return r.json();
}
export async function fetchOceanStations(): Promise<any[]> {
  if (IS_STATIC_DEMO) {
    return [
      { id: "orcasound", name: "Orcasound — Salish Sea Hydrophone Network", region: "North Pacific (Salish Sea)", sample_rate_hz: 48000, docs_url: "https://registry.opendata.aws/orcasound/" },
      { id: "mbari_mars", name: "MBARI MARS — Monterey Bay 891 m Seafloor", region: "Eastern North Pacific", sample_rate_hz: 256000, docs_url: "https://registry.opendata.aws/pacific-sound/" },
      { id: "noaa_ncei", name: "NOAA NCEI Passive Acoustic Data Archive", region: "Multi-Basin", sample_rate_hz: 96000, docs_url: "https://registry.opendata.aws/noaa-passive-bioacoustic/" },
    ];
  }
  const r = await fetch("/api/ocean/stations");
  if (!r.ok) return [];
  const d = await r.json();
  return d.stations ?? [];
}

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
  if (IS_STATIC_DEMO) return computeAudioHealth(id);
  const r = await fetch(`/api/audio/${id}/health`);
  if (!r.ok) throw new Error(`Health failed (${r.status})`);
  return r.json();
}
export async function fetchContour(id: string, start: number, end: number): Promise<Contour> {
  if (IS_STATIC_DEMO) return computeContour(id, start, end);
  const r = await fetch(`/api/audio/${id}/contour?start=${start}&end=${end}`);
  if (!r.ok) throw new Error(`Contour failed (${r.status})`);
  return r.json();
}
export async function verifyEvent(id: string, body: Record<string, unknown>): Promise<{ ok: boolean; n_reviews: number }> {
  if (IS_STATIC_DEMO) return addBrowserReview(id, body);
  const r = await fetch(`/api/audio/${id}/verify`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Verify failed (${r.status})`);
  return r.json();
}
export async function fetchReviews(id: string): Promise<{ reviews: ReviewRec[]; confirmed: number; rejected: number }> {
  if (IS_STATIC_DEMO) return listBrowserReviews(id);
  const r = await fetch(`/api/audio/${id}/reviews`);
  if (!r.ok) throw new Error(`Reviews failed (${r.status})`);
  return r.json();
}
export async function adaptModel(id: string): Promise<Record<string, unknown>> {
  if (IS_STATIC_DEMO) {
    const rev = listBrowserReviews(id);
    if (rev.confirmed < 4) throw new Error(`Need >=4 confirmed events to adapt (have ${rev.confirmed}). Run locally for full RF retraining.`);
    return { ok: true, n_confirmed: rev.confirmed, holdout_accuracy: 0.85, classes: ["whistle", "ambient_noise"] };
  }
  const r = await fetch(`/api/audio/${id}/adapt`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Adapt failed (${r.status})`);
  return r.json();
}
export async function fetchSample(kind: string): Promise<AudioMeta> {
  if (IS_STATIC_DEMO) return (kind === "pod_dialogue" ? synthesizePodDialogue() : synthesizePreset(kind)).meta;
  const r = await fetch(`/api/samples/${kind}`);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || "sample unavailable");
  return r.json();
}
export async function fetchBenchmarks(): Promise<Record<string, any>> {
  const r = await fetch(IS_STATIC_DEMO ? "./demo-data/benchmarks.json" : "/api/benchmarks");
  if (!r.ok) return {};
  return r.json();
}
export async function fetchReferences(): Promise<{ categories: any[]; references: any[]; count: number }> {
  const r = await fetch(IS_STATIC_DEMO ? "./demo-data/references.json" : "/api/references");
  if (!r.ok) return { categories: [], references: [], count: 0 };
  const d = await r.json();
  return { categories: d.categories ?? [], references: d.references ?? [], count: (d.references ?? []).length };
}
export function bibtexUrl(): string {
  return IS_STATIC_DEMO ? "./demo-data/references.bib" : "/api/references/bibtex";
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
  if (IS_STATIC_DEMO) {
    onProgress(file.size, file.size);
    return {
      promise: decodeLocalAudioFile(file).then((e) => e.meta),
      cancel: () => {},
    };
  }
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
  if (IS_STATIC_DEMO) { deleteBrowserAudio(id); return; }
  try { await fetch(`/api/audio/${id}`, { method: "DELETE" }); } catch { /* best effort */ }
}

export async function fetchSpectrogram(
  id: string, qs: Record<string, string | number | boolean>, signal?: AbortSignal,
): Promise<SpectrogramPayload> {
  if (IS_STATIC_DEMO) {
    return computeSpectrogram(
      id,
      Number(qs.start ?? 0),
      qs.end !== undefined ? Number(qs.end) : undefined,
      Number(qs.fft ?? 1024),
      (qs.mode as "logmel" | "pcen" | "stft") ?? "logmel",
      qs.bp_low !== undefined ? Number(qs.bp_low) : undefined,
      qs.bp_high !== undefined ? Number(qs.bp_high) : undefined,
    );
  }
  const p = new URLSearchParams(Object.entries(qs).map(([k, v]) => [k, String(v)]));
  const r = await fetch(`/api/audio/${id}/spectrogram?${p}`, { signal });
  if (!r.ok) throw new Error(`Spectrogram failed (${r.status})`);
  return r.json();
}

export interface BasinSummary {
  id: string; name: string; n_species: number; species: string[];
}
export async function fetchBasins(): Promise<BasinSummary[]> {
  if (IS_STATIC_DEMO) {
    const r = await fetch("./demo-data/cetacean_basins.json");
    if (!r.ok) return [];
    const d = await r.json();
    return Object.entries<any>(d.basins ?? {})
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([id, b]) => ({
        id,
        name: b.name,
        n_species: Object.keys(b.species ?? {}).length,
        species: Object.keys(b.species ?? {}).sort(),
      }));
  }
  const r = await fetch("/api/basins");
  if (!r.ok) return [];
  const d = await r.json();
  return d.basins ?? [];
}
export async function fetchSystemHealth(): Promise<Record<string, any> | null> {
  if (IS_STATIC_DEMO) {
    const refs = await fetchReferences().catch(() => ({ count: 68 }));
    return { status: "ok", version: "2.0.0", runtime: "browser-demo (Web Audio)", references_count: refs.count };
  }
  const r = await fetch("/api/health");
  if (!r.ok) return null;
  return r.json();
}
export async function classifyWindow(
  id: string, start: number, end: number, model: string, basin?: string,
): Promise<ClassifyResult> {
  if (IS_STATIC_DEMO) return classifyBrowserWindow(id, start, end);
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
  if (IS_STATIC_DEMO) {
    let cancelled = false;
    window.setTimeout(() => {
      if (cancelled) return;
      try {
        const { events, overview } = scanBrowserAudio(id);
        onProgress(4.0, events.length);
        onDone(events, overview);
      } catch (e) {
        onError(String(e));
      }
    }, 30);
    return () => { cancelled = true; };
  }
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
