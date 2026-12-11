// Thin API client — talks to the FastAPI service on the same origin.
export interface AudioMeta {
  id: string; name: string; display_name?: string; format: string;
  sample_rate: number; channels: number; frames: number;
  duration_s: number; size_bytes: number; path?: string;
}
export interface DetectedEvent {
  start_s: number; end_s: number; label: string; what: string;
  confidence: number; confidence_pct: number; peak_freq_hz: number;
  explanation?: string;
}
export interface SpectrogramPayload {
  start: number; end: number; sample_rate: number; analysis_rate: number;
  axis: "mel" | "stft"; fft: number; mode: string; shape: number[];
  z: number[][]; gradcam?: number[][];
}
export interface ClassifyResult {
  label: string; confidence: number; peak_freq_hz?: number;
  bandwidth_hz?: number; probs: Record<string, number>;
  model: string; abstained: boolean;
}

export async function uploadAudio(file: File): Promise<AudioMeta> {
  const fd = new FormData();
  fd.append("file", file);
  const r = await fetch("/api/audio/upload", { method: "POST", body: fd });
  if (!r.ok) throw new Error(`Upload failed (${r.status})`);
  return r.json();
}

export async function openLocal(path: string): Promise<AudioMeta> {
  const r = await fetch("/api/audio/open-local", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Open failed (${r.status})`);
  return r.json();
}

export async function fetchSpectrogram(id: string, qs: Record<string, string | number | boolean>): Promise<SpectrogramPayload> {
  const p = new URLSearchParams(Object.entries(qs).map(([k, v]) => [k, String(v)]));
  const r = await fetch(`/api/audio/${id}/spectrogram?${p}`);
  if (!r.ok) throw new Error(`Spectrogram failed (${r.status})`);
  return r.json();
}

export async function classifyWindow(id: string, start: number, end: number, model: string): Promise<ClassifyResult> {
  const r = await fetch(`/api/audio/${id}/classify?start=${start}&end=${end}&model=${model}`);
  if (!r.ok) throw new Error(`Classify failed (${r.status})`);
  return r.json();
}

export function clipUrl(id: string, qs: Record<string, string | number>): string {
  const p = new URLSearchParams(Object.entries(qs).map(([k, v]) => [k, String(v)]));
  return `/api/audio/${id}/clip?${p}`;
}

// SSE scan: streams progress + events as the server walks the file.
export function scanAudio(
  id: string,
  onEvent: (e: DetectedEvent) => void,
  onProgress: (scanned_s: number, eventsFound: number) => void,
  onDone: (events: DetectedEvent[], overview: number[][]) => void,
  onError: (msg: string) => void,
): () => void {
  let closed = false;
  (async () => {
    try {
      const start = await fetch(`/api/audio/${id}/scan`, { method: "POST" });
      if (!start.ok) throw new Error(`Scan start failed (${start.status})`);
      const { job_id } = await start.json();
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
          else if (msg.type === "error") onError(msg.message);
        }
      }
    } catch (e) {
      if (!closed) onError(String(e));
    }
  })();
  return () => { closed = true; };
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

export const fmtTime = (s: number) => {
  const m = Math.floor(s / 60), sec = s - m * 60;
  return `${String(m).padStart(2, "0")}:${sec < 10 ? "0" : ""}${sec.toFixed(1)}`;
};

export const PLAIN: Record<string, [string, string]> = {
  whistle: ["Dolphin Whistle", "Strong narrow tone — a bottlenose communication whistle."],
  click: ["Dolphin Click", "Very short broadband pulse — echolocation."],
  burst_pulse: ["Burst Pulse", "Rapid pulse burst — a social, squeaky call."],
  ambient_noise: ["Ocean Noise", "Background sound with no clear dolphin call."],
  ocean_noise: ["Ocean Noise", "Background sound with no clear dolphin call."],
};
