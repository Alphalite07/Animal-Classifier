import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  uploadWithProgress, openLocal, deleteAudio, fetchSpectrogram, classifyWindow, clipUrl,
  segmentsZipUrl, fetchBasins, fetchSample, IS_STATIC_DEMO,
  buildClipBlob, buildRavenText, buildAudacityText,
  scanAudio, cancelJob, setScanJobListener, fmtClock, fmtDur, fmtBytes, PLAIN,
  fetchHealth, fetchContour, verifyEvent, fetchReviews, adaptModel,
  type AudioMeta, type DetectedEvent, type SpectrogramPayload, type ClassifyResult,
  type AudioHealth, type Contour, type ReviewRec, type BasinSummary,
} from "../api";
import SpectrogramCanvas from "../components/SpectrogramCanvas";
import Minimap from "../components/Minimap";
import StreamingPlayer from "../components/StreamingPlayer";

// The workbench. Opens on the FULL recording (Fit All) — never locked into a
// 4-second window. Simple mode = zero-jargon defaults; Research reveals DSP,
// exact telemetry, Grad-CAM, Raven export. The whole-recording summary is
// kept strictly separate from the current-window/moment verdict.
interface Props {
  research: boolean;
  modelPreset: string;
  externalAudio?: AudioMeta | null;
  onAudioChange?: (meta: AudioMeta | null) => void;
  jumpTarget?: { start: number; end: number; nonce: number } | null;
}

const SAMPLES = [
  { name: "Pod Dialogue (18s)", file: "pod_dialogue" },
  { name: "Bottlenose Whistle", file: "whistle" },
  { name: "Click Train", file: "click" },
  { name: "Ocean Noise", file: "ambient" },
];

const ZOOM_PRESETS: [string, number][] = [["Fit All", -1], ["5m", 300], ["1m", 60], ["15s", 15], ["4s", 4]];
const MIN_ZOOM_S = 0.2;
const DEBOUNCE_MS = 120;

export default function ListenDetect({ research, modelPreset, externalAudio, onAudioChange, jumpTarget }: Props) {
  const [audio, setAudio] = useState<AudioMeta | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");
  const [events, setEvents] = useState<DetectedEvent[]>([]);
  const [scanned, setScanned] = useState(0);
  const [overview, setOverview] = useState<number[][]>([]);
  const [scanJobId, setScanJobId] = useState<string | null>(null);
  const [scanning, setScanning] = useState(false);
  // viewport [start, end) — null = Fit All (full recording)
  const [view, setView] = useState<{ start: number; end: number } | null>(null);
  const [spec, setSpec] = useState<SpectrogramPayload | null>(null);
  const [specStale, setSpecStale] = useState(false);
  const [result, setResult] = useState<ClassifyResult | null>(null);
  const [resultWindow, setResultWindow] = useState<{ start: number; end: number } | null>(null);
  const [hover, setHover] = useState("");
  const [localPath, setLocalPath] = useState("");
  const [speed, setSpeed] = useState(1);
  const [cleanNoise, setCleanNoise] = useState(false);
  const [modelKind, setModelKind] = useState(modelPreset === "standard" ? "standard" : "starter");
  const [playing, setPlaying] = useState(false);
  const [playheadTick, setPlayheadTick] = useState(0);
  const [seekSig, setSeekSig] = useState<{ t: number; nonce: number } | null>(null);
  const [uploadProg, setUploadProg] = useState<{ loaded: number; total: number } | null>(null);
  const [sortByConf, setSortByConf] = useState(false);
  const [showShortcuts, setShowShortcuts] = useState(false);
  // Research DSP state
  const [bpLow, setBpLow] = useState(50);
  const [bpHigh, setBpHigh] = useState(11025);
  const [fft, setFft] = useState(1024);
  const [mode, setMode] = useState<"logmel" | "pcen" | "stft">("logmel");
  const [gradcam, setGradcam] = useState(false);
  const [showDsp, setShowDsp] = useState(false);
  const [health, setHealth] = useState<AudioHealth | null>(null);
  const [contour, setContour] = useState<Contour | null>(null);
  const [showContour, setShowContour] = useState(false);
  const [reviews, setReviews] = useState<ReviewRec[]>([]);
  const [adaptMsg, setAdaptMsg] = useState("");
  const [basins, setBasins] = useState<BasinSummary[]>([]);
  const [basin, setBasin] = useState("");
  const [exportVerifiedOnly, setExportVerifiedOnly] = useState(false);

  const cancelScanRef = useRef<(() => void) | null>(null);
  const cancelUploadRef = useRef<(() => void) | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const playheadRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const debounceRef = useRef<number | null>(null);
  const audioIdRef = useRef<string | null>(null);
  const eventsRef = useRef<DetectedEvent[]>([]);
  eventsRef.current = events;
  const viewRef = useRef(view);
  viewRef.current = view;
  const duration = audio?.duration_s ?? 0;

  useEffect(() => { setModelKind(modelPreset === "standard" ? "standard" : "starter"); }, [modelPreset]);

  // v1.2.0: load ocean basin registry for Research mode selector
  useEffect(() => {
    if (!research || basins.length > 0) return;
    fetchBasins().then(setBasins).catch(() => setBasins([]));
  }, [research, basins.length]);

  const effectiveView = useMemo(() => {
    if (!audio) return { start: 0, end: 4 };
    if (view) return view;
    return { start: 0, end: duration || 4 };
  }, [audio, view, duration]);

  // Pillar 4/3: load health + persisted reviews whenever a recording opens
  useEffect(() => {
    if (!audio?.id) { setHealth(null); setReviews([]); return; }
    fetchHealth(audio.id).then(setHealth).catch(() => setHealth(null));
    fetchReviews(audio.id).then((d) => setReviews(d.reviews)).catch(() => setReviews([]));
  }, [audio?.id]);

  // Pillar 5: contour for the visible span (Research + toggle on)
  useEffect(() => {
    if (!audio?.id || !showContour) { setContour(null); return; }
    const v = effectiveView;
    fetchContour(audio.id, v.start, Math.min(v.end, v.start + 60))
      .then(setContour).catch(() => setContour(null));
  }, [audio?.id, showContour, effectiveView.start, effectiveView.end]);

  const reviewVerdict = async (e: DetectedEvent, idx: number, verdict: string) => {
    if (!audio) return;
    try {
      await verifyEvent(audio.id, { verdict, event_index: idx, start_s: e.start_s, end_s: e.end_s, label: e.label });
      const d = await fetchReviews(audio.id);
      setReviews(d.reviews);
    } catch (err) { setError(String(err)); }
  };

  const doAdapt = async () => {
    if (!audio) return;
    setAdaptMsg("Adapting…");
    try {
      const r = await adaptModel(audio.id) as any;
      setAdaptMsg(`Adapted on ${r.n_confirmed} confirmed clips · hold-out accuracy ${(r.holdout_accuracy * 100).toFixed(1)}% · classes: ${(r.classes ?? []).join(", ")}`);
    } catch (err) { setAdaptMsg(String(err)); }
  };

  const bp = useMemo<{ lo?: number; hi?: number }>(() => {
    if (cleanNoise) return { lo: 2000, hi: 24000 };
    if (research) return { lo: bpLow, hi: bpHigh };
    return {};
  }, [cleanNoise, research, bpLow, bpHigh]);

  const setViewport = useCallback((start: number, end: number, fitAll = false) => {
    if (!audioIdRef.current) return;
    const dur = duration;
    if (fitAll || dur <= 0) { setView(null); return; }
    const span = Math.min(Math.max(end - start, MIN_ZOOM_S), dur);
    let s = Math.max(0, Math.min(start, dur - span));
    setView({ start: s, end: s + span });
  }, [duration]);

  const zoomAt = useCallback((anchor: number, factor: number) => {
    const v = viewRef.current;
    const dur = duration;
    if (!dur) return;
    const span = v ? v.end - v.start : dur;
    const newSpan = Math.min(Math.max(span * factor, MIN_ZOOM_S), dur);
    const frac = span > 0 ? (anchor - (v?.start ?? 0)) / span : 0.5;
    let s = anchor - frac * newSpan;
    s = Math.max(0, Math.min(s, dur - newSpan));
    setViewport(s, s + newSpan, newSpan >= dur - 0.01);
  }, [duration, setViewport]);

  const panBy = useCallback((dt: number) => {
    const v = viewRef.current;
    const dur = duration;
    if (!v || !dur) return;
    const span = v.end - v.start;
    const s = Math.max(0, Math.min(v.start + dt, dur - span));
    setViewport(s, s + span);
  }, [duration, setViewport]);

  const zoomPreset = useCallback((secs: number) => {
    const dur = duration;
    if (!dur) return;
    if (secs < 0) { setViewport(0, dur, true); return; }
    const span = Math.min(secs, dur);
    const mid = playheadRef.current;
    const s = Math.max(0, Math.min(mid - span / 2, dur - span));
    setViewport(s, s + span);
  }, [duration, setViewport]);

  const seekTo = useCallback((t: number) => {
    const dur = duration;
    const target = Math.max(0, Math.min(t, dur));
    playheadRef.current = target;
    setPlayheadTick((n) => n + 1);
    setSeekSig((prev) => ({ t: target, nonce: (prev?.nonce ?? 0) + 1 }));
    // keep the playhead visible: recenter the viewport only if it's off-screen
    const v = viewRef.current;
    if (v && (target < v.start || target > v.end)) {
      const span = v.end - v.start;
      const s = Math.max(0, Math.min(target - span / 2, dur - span));
      setViewport(s, s + span);
    }
  }, [duration, setViewport]);

  // ---- spectrogram load (debounced + abortable; previous canvas stays as stale tile)
  const loadSpec = useCallback((immediate = false) => {
    if (!audio || audioIdRef.current !== audio.id) return;
    const fire = () => {
      abortRef.current?.abort();
      const ac = new AbortController();
      abortRef.current = ac;
      const aid = audio.id;
      setSpecStale(true);
      fetchSpectrogram(aid, {
        start: effectiveView.start, end: effectiveView.end, fft, mode,
        ...(bp.lo ? { bp_low: bp.lo } : {}), ...(bp.hi ? { bp_high: bp.hi } : {}),
        ...(gradcam && research ? { gradcam: true } : {}),
      }, ac.signal)
        .then((s) => {
          if (ac.signal.aborted || audioIdRef.current !== aid) return;
          setSpec(s); setSpecStale(false);
        })
        .catch(() => { if (!ac.signal.aborted) setSpecStale(false); });
      // verdict only for tight windows (never judge 29 min as one window)
      const span = effectiveView.end - effectiveView.start;
      if (span <= 60) {
        classifyWindow(aid, effectiveView.start, Math.min(effectiveView.end, effectiveView.start + 2), modelKind, research && basin ? basin : undefined)
          .then((c) => { if (audioIdRef.current === aid) { setResult(c); setResultWindow({ start: effectiveView.start, end: Math.min(effectiveView.end, effectiveView.start + 2) }); } })
          .catch(() => { /* non-fatal */ });
      } else {
        setResult(null); setResultWindow(null);
      }
    };
    if (immediate) { fire(); return; }
    if (debounceRef.current) window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(fire, DEBOUNCE_MS);
  }, [audio, effectiveView, bp, fft, mode, gradcam, research, modelKind, basin]);

  useEffect(() => { loadSpec(); }, [loadSpec]);

  // playhead-follow: when playing crosses the right edge, page the viewport
  useEffect(() => {
    if (!playing) return;
    const iv = window.setInterval(() => {
      const v = viewRef.current;
      if (!v) return; // Fit All: everything visible
      const t = playheadRef.current;
      if (t > v.end) {
        const span = v.end - v.start;
        setViewport(Math.max(0, Math.min(t - span * 0.1, duration - span)), Math.max(0, Math.min(t - span * 0.1, duration - span)) + span);
      }
    }, 300);
    return () => window.clearInterval(iv);
  }, [playing, duration, setViewport]);

  // ---- scanning
  const doScan = useCallback((meta: AudioMeta) => {
    cancelScanRef.current?.();
    setEvents([]); setScanned(0); setOverview([]); setScanning(true);
    setBusy("Scanning… events appear live");
    cancelScanRef.current = scanAudio(meta.id,
      (e) => { if (audioIdRef.current === meta.id) setEvents((prev) => [...prev, e]); },
      (s) => { if (audioIdRef.current === meta.id) setScanned(s); },
      (evs, ov) => {
        if (audioIdRef.current !== meta.id) return;
        setEvents(evs); setOverview(ov); setBusy(""); setScanning(false);
        void loadSpec(true);
      },
      (m) => { if (audioIdRef.current === meta.id) { setBusy(""); setScanning(false); setError(`Scan error: ${m}`); } },
      () => { if (audioIdRef.current === meta.id) { setScanning(false); setBusy(""); } },
    );
  }, [loadSpec]);

  useEffect(() => { setScanJobListener((jobId) => setScanJobId(jobId)); return () => setScanJobListener(null); }, []);

  const resetForNewFile = useCallback((keepTemp?: string | null) => {
    // file-switch isolation: abort SSE, stop playback, clear stale state
    cancelScanRef.current?.();
    cancelUploadRef.current?.();
    abortRef.current?.abort();
    if (debounceRef.current) window.clearTimeout(debounceRef.current);
    setPlaying(false);
    setError(""); setBusy("");
    setEvents([]); setScanned(0); setOverview([]); setScanning(false); setScanJobId(null);
    setView(null); setSpec(null); setSpecStale(false); setResult(null); setResultWindow(null);
    playheadRef.current = 0; setPlayheadTick(0);
    setUploadProg(null);
    const prev = audioIdRef.current;
    audioIdRef.current = keepTemp ?? null;
    if (prev && prev !== keepTemp) void deleteAudio(prev);
  }, []);

  const adoptFile = useCallback((meta: AudioMeta) => {
    resetForNewFile(meta.id);
    audioIdRef.current = meta.id;
    setAudio(meta);
    onAudioChange?.(meta);
    setView(null); // Fit All immediately
    playheadRef.current = 0;
    doScan(meta);
  }, [resetForNewFile, doScan, onAudioChange]);

  useEffect(() => {
    if (externalAudio && externalAudio.id !== audioIdRef.current) {
      adoptFile(externalAudio);
    }
  }, [externalAudio, adoptFile]);

  const lastJumpNonce = useRef(-1);
  useEffect(() => {
    if (jumpTarget && jumpTarget.nonce !== lastJumpNonce.current && audio) {
      lastJumpNonce.current = jumpTarget.nonce;
      seekTo(jumpTarget.start);
      setViewport(Math.max(0, jumpTarget.start - 0.5), Math.min(duration || jumpTarget.end + 1, jumpTarget.end + 1.5));
    }
  }, [jumpTarget, audio, duration, seekTo, setViewport]);

  const onFile = async (f: File) => {
    resetForNewFile();
    setBusy("Uploading…");
    try {
      const up = uploadWithProgress(f, (loaded, total) => setUploadProg({ loaded, total }));
      cancelUploadRef.current = up.cancel;
      const meta = await up.promise;
      cancelUploadRef.current = null;
      setUploadProg(null);
      adoptFile(meta);
    } catch (e) {
      cancelUploadRef.current = null;
      setUploadProg(null);
      setBusy("");
      setError(String(e).replace(/^Error:\s*/, ""));
    }
  };

  const onSample = async (kind: string) => {
    resetForNewFile();
    setBusy("Loading sample…");
    try {
      const meta = await fetchSample(kind);
      adoptFile(meta);
    } catch (e) { setBusy(""); setError(String(e).replace(/^Error:\s*/, "")); }
  };

  const onOpenLocal = async () => {
    if (!localPath.trim()) return;
    resetForNewFile();
    setBusy("Opening local file (zero-copy)…");
    try {
      const meta = await openLocal(localPath.trim());
      adoptFile(meta);
    } catch (e) { setBusy(""); setError(String(e).replace(/^Error:\s*/, "")); }
  };

  const onCloseFile = useCallback(() => {
    const id = audioIdRef.current;
    resetForNewFile();
    setAudio(null);
    onAudioChange?.(null);
    if (id) void deleteAudio(id);
    if (fileRef.current) fileRef.current.value = "";
  }, [resetForNewFile, onAudioChange]);

  // keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      const evs = eventsRef.current;
      switch (e.key) {
        case " ": e.preventDefault(); setPlaying((p) => !p); break;
        case "ArrowLeft": panBy(-(effectiveView.end - effectiveView.start) * 0.25); break;
        case "ArrowRight": panBy((effectiveView.end - effectiveView.start) * 0.25); break;
        case "+": case "=": zoomAt((effectiveView.start + effectiveView.end) / 2, 0.6); break;
        case "-": case "_": zoomAt((effectiveView.start + effectiveView.end) / 2, 1.7); break;
        case "0": setViewport(0, duration, true); break;
        case "[": {
          const prev = [...evs].reverse().find((ev) => ev.start_s < playheadRef.current - 0.01);
          if (prev) seekTo(prev.start_s); break;
        }
        case "]": {
          const next = evs.find((ev) => ev.start_s > playheadRef.current + 0.01);
          if (next) seekTo(next.start_s); break;
        }
        case "?": setShowShortcuts((s) => !s); break;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [duration, effectiveView, panBy, zoomAt, setViewport, seekTo]);

  // ---- derived display data
  const plain = result ? (PLAIN[result.label] ?? [result.label, ""]) : null;
  const clip = audio ? clipUrl(audio.id, {
    start: effectiveView.start,
    end: Math.min(effectiveView.end, effectiveView.start + 60),
    speed,
    ...(bp.lo ? { bp_low: bp.lo } : {}), ...(bp.hi ? { bp_high: bp.hi } : {}),
  }) : null;

  const vocalSeconds = useMemo(() => events.reduce((a, e) => a + Math.max(0, e.end_s - e.start_s), 0), [events]);
  const topMoment = useMemo(() => (events.length ? [...events].sort((a, b) => b.confidence - a.confidence)[0] : null), [events]);
  const sortedEvents = useMemo(() => (sortByConf ? [...events].sort((a, b) => b.confidence - a.confidence) : events), [events, sortByConf]);
  const spanS = effectiveView.end - effectiveView.start;
  const zoomedOut = spanS > 30;

  const download = (name: string, content: string, mime = "text/plain") => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([content], { type: mime }));
    a.download = name; a.click();
    URL.revokeObjectURL(a.href);
  };

  const labHtml = () => `<!DOCTYPE html><html><head><meta charset="utf-8"><title>DELPHINUS Lab Report</title>
<style>body{font-family:Inter,Helvetica,sans-serif;max-width:820px;margin:40px auto;color:#111}td{border-bottom:1px solid #ddd;padding:6px 8px}table{border-collapse:collapse;width:100%}</style></head><body>
<h1>DELPHINUS Lab Report — ${audio?.display_name ?? audio?.name ?? "recording"}</h1>
<p>Whole recording: ${fmtDur(duration)} · ${events.length} dolphin moment(s) · ${vocalSeconds.toFixed(1)} s vocalisation</p>
<p>Selected window verdict: <strong>${result?.abstained ? "Uncertain — mostly ocean noise" : (plain?.[0] ?? "—")}</strong> (${result ? Math.round(result.confidence * 100) : 0}% confidence)</p>
<p>${plain?.[1] ?? ""}</p>
<table><tr><td>Duration</td><td>${duration} s</td></tr>
<tr><td>Native sample rate</td><td>${audio?.sample_rate ?? 0} Hz</td></tr>
<tr><td>Model</td><td>${result?.model ?? modelKind}</td></tr></table>
<h2>Detected moments</h2><table>${events.map((e) => `<tr><td>${e.start_s}s–${e.end_s}s</td><td>${e.what}</td><td>${e.confidence_pct}%</td></tr>`).join("")}</table>
<p style="color:#666;font-size:11px">Generated by DELPHINUS. Simulated presets are labelled as such.</p></body></html>`;

  return (
    <div>
      {error && (
        <div className="mb-3 flex items-start justify-between gap-3 rounded-md border border-amber/60 bg-surface px-4 py-3" role="alert">
          <span className="text-[13px] text-ink">{error}</span>
          <button className="pill flex-none" onClick={() => setError("")}>Dismiss</button>
        </div>
      )}

      {/* input strip */}
      <div className="flex flex-wrap items-center gap-3">
        <div
          className="flex min-w-[260px] flex-1 items-center gap-3 rounded-lg border border-dashed border-hairline bg-surface px-4 py-3"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) onFile(f); }}
        >
          <button className="pill" onClick={() => fileRef.current?.click()}>Choose file</button>
          <span className="text-[12px] text-secondary">
            {research ? "Drop WAV/FLAC — streamed, any size" : "Drop any dolphin recording (WAV/FLAC — supports huge 500 MB+ files)"}
          </span>
          <input ref={fileRef} type="file" accept=".wav,.flac,.ogg" className="hidden"
            onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) void onFile(f); }} />
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="label-caps">{research ? "Preset" : "Try a sample"}</span>
          {SAMPLES.map((s) => (
            <button key={s.file} className="pill" onClick={() => void onSample(s.file)}>{s.name}</button>
          ))}
        </div>
        <select value={modelKind} onChange={(e) => setModelKind(e.target.value)} aria-label="Model">
          <option value="starter">Starter (Fast · CPU)</option>
          <option value="standard">Standard — SmallCNN + Time-Roll</option>
          <option value="research">Research — Perch 2.0 / Wav2Vec2</option>
        </select>
        {research && (
          <select value={basin} onChange={(e) => setBasin(e.target.value)} aria-label="Ocean Basin">
            <option value="">All Ocean Basins (unfiltered)</option>
            {basins.map((b) => (
              <option key={b.id} value={b.id}>{b.name} ({b.n_species} sp.)</option>
            ))}
          </select>
        )}
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        {!IS_STATIC_DEMO && (
          <>
            <input type="text" placeholder={research ? "Local path, e.g. D:\\hydrophone\\recording.wav" : "Big file already on this computer? Paste its path…"}
              className="min-w-[280px] flex-1" value={localPath} onChange={(e) => setLocalPath(e.target.value)} />
            <button className="ghost-btn" onClick={() => void onOpenLocal()}>Open Large Local File</button>
          </>
        )}
        {audio && (
          <button className="ghost-btn" onClick={onCloseFile}>Close / Clear</button>
        )}
        {busy ? <span className="note">{busy}</span> : null}
        {audio ? (
          <span className="note mono">
            {audio.display_name ?? audio.name} · {fmtDur(audio.duration_s)} · {(audio.sample_rate / 1000).toFixed(1)} kHz · Nyquist {(audio.sample_rate / 2000).toFixed(1)} kHz
          </span>
        ) : null}
      </div>

      {/* upload progress + cancel */}
      {uploadProg && (
        <div className="mt-3 flex items-center gap-3">
          <div className="h-[3px] flex-1 bg-hairline">
            <div className="h-full bg-signal transition-all" style={{ width: `${(uploadProg.loaded / Math.max(1, uploadProg.total)) * 100}%` }} />
          </div>
          <span className="mono text-[11px] text-secondary">
            {fmtBytes(uploadProg.loaded)} / {fmtBytes(uploadProg.total)} · {Math.round((uploadProg.loaded / Math.max(1, uploadProg.total)) * 100)}%
          </span>
          <button className="pill" onClick={() => cancelUploadRef.current?.()}>Cancel</button>
        </div>
      )}

      {/* minimap + scan status */}
      {audio && (overview.length > 0 || scanning) && (
        <div className="mt-4">
          <Minimap overview={overview} events={events} duration={duration}
            viewStart={effectiveView.start} viewEnd={effectiveView.end}
            playheadS={playheadRef.current}
            onViewport={(s, e2) => setViewport(s, e2, e2 - s >= duration - 0.01)}
            onJump={(t) => { playheadRef.current = t; setPlayheadTick((n) => n + 1); }} />
          <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1">
            <span className="note mono">
              {scanning
                ? `Scanning ${fmtDur(scanned)} / ${fmtDur(duration)} · ${events.length} dolphin sound${events.length === 1 ? "" : "s"} found`
                : `${fmtDur(duration)} recording · ${events.length} dolphin sound${events.length === 1 ? "" : "s"} found — drag the brush to explore`}
            </span>
            {scanning && scanJobId && (
              <button className="pill" onClick={() => void cancelJob(scanJobId)}>Cancel Scan</button>
            )}
          </div>
        </div>
      )}

      {/* zoom presets */}
      {audio && (
        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          {ZOOM_PRESETS.map(([label, secs]) => {
            const active = secs < 0 ? !view : Math.abs(spanS - secs) < 1;
            return (
              <button key={label} className={`pill ${active ? "on" : ""}`}
                onClick={() => zoomPreset(secs)}>{label}</button>
            );
          })}
          <button className="pill" onClick={() => zoomAt((effectiveView.start + effectiveView.end) / 2, 1.7)} aria-label="Zoom out">−</button>
          <button className="pill" onClick={() => zoomAt((effectiveView.start + effectiveView.end) / 2, 0.6)} aria-label="Zoom in">+</button>
          <button className="pill" onClick={() => panBy(-spanS * 0.5)} aria-label="Pan left">&lt;</button>
          <button className="pill" onClick={() => panBy(spanS * 0.5)} aria-label="Pan right">&gt;</button>
          <span className="mono ml-2 text-[11px] text-secondary">
            {fmtClock(effectiveView.start, spanS, duration)} → {fmtClock(effectiveView.end, spanS, duration)}
            {spec ? ` · ${spec.resolution_mode}` : ""}
          </span>
          <button className="pill ml-auto" onClick={() => setShowShortcuts((s) => !s)} title="Keyboard shortcuts">?</button>
        </div>
      )}
      {showShortcuts && (
        <div className="mt-2 rounded-md border border-hairline bg-surface px-4 py-3 text-[12px] leading-relaxed text-secondary">
          <span className="mono">Space</span> play/pause · <span className="mono">←/→</span> pan · <span className="mono">+/−</span> zoom ·{" "}
          <span className="mono">0</span> fit full recording · <span className="mono">[ ]</span> jump to prev/next dolphin call ·{" "}
          <span className="mono">wheel</span> zoom at cursor · <span className="mono">drag</span> box-zoom · <span className="mono">double-click</span> reset
        </div>
      )}

      {/* continuous streaming player */}
      <div className="hairline mt-3 pt-1">
        <StreamingPlayer
          audioId={audio?.id ?? null} duration={duration} speed={speed}
          bpLow={bp.lo} bpHigh={bp.hi}
          playheadRef={playheadRef} playing={playing} onPlayingChange={setPlaying}
          onPlayhead={() => setPlayheadTick((n) => n + 1)}
          seekSignal={seekSig}
        />
        <div className="flex flex-wrap items-center gap-2 pb-1">
          <button className={`pill ${speed === 0.25 ? "on" : ""}`} onClick={() => setSpeed(0.25)}
            title="Dolphins whistle above human hearing — slowing down makes them easy to hear">
            Slow Down to Hear Dolphins (0.25×)
          </button>
          <button className={`pill ${speed === 0.5 ? "on" : ""}`} onClick={() => setSpeed(0.5)}>0.5×</button>
          <button className={`pill ${speed === 1 ? "on" : ""}`} onClick={() => setSpeed(1)}>1× Normal</button>
          <button className={`pill ${cleanNoise ? "on" : ""}`} onClick={() => setCleanNoise(!cleanNoise)}>
            {research ? "Clean Ocean Noise (2–24 kHz)" : "Clean Ocean Noise"}
          </button>
          {research && (
            <button className="pill" onClick={() => setShowDsp(!showDsp)}>{showDsp ? "Hide DSP" : "DSP & Overlay"}</button>
          )}
        </div>
      </div>

      {/* hero spectrogram */}
      <SpectrogramCanvas contour={showContour ? (contour?.points ?? []) : undefined} data={spec} height={380}
        playheadS={playheadRef.current + playheadTick * 0}
        events={events} totalDuration={duration} stale={specStale}
        onSeek={(s) => seekTo(s)}
        onHover={setHover}
        onZoomBox={(s, e2) => setViewport(s, e2)}
        onWheelZoom={(anchor, factor) => zoomAt(anchor, factor)}
        onReset={() => setViewport(0, duration, true)}
      />
      <div className="flex flex-wrap justify-between gap-2">
        <span className="note mono">{hover || `${fmtClock(effectiveView.start, spanS, duration)} – ${fmtClock(effectiveView.end, spanS, duration)}`}</span>
        {research && spec ? <span className="note mono">{spec.mode} · FFT {spec.fft} · {spec.axis} axis · {spec.shape[0]}×{spec.shape[1]} · {spec.resolution_mode}</span> : null}
      </div>
      {zoomedOut && audio && (
        <p className="note mt-1 text-amber">
          Wide view — click a dolphin moment or zoom in to inspect single-call confidence &amp; Grad-CAM.
        </p>
      )}
      {health && (
        <div className="mt-2 flex flex-wrap items-center gap-2" aria-label="Audio health">
          <span className={`pill ${health.ok ? "on" : ""}`} title={health.warnings.join(" · ") || "Audio looks clean"}>
            {health.ok ? "✓ Audio health OK" : "⚠ Audio health"} · SNR {health.snr_db.toFixed(1)} dB · peak {health.peak.toFixed(2)}
          </span>
          {health.warnings.map((w) => (
            <span key={w} className="note text-amber">{w}</span>
          ))}
          {research && (
            <button className={`pill ${showContour ? "on" : ""}`} onClick={() => setShowContour(!showContour)}>
              Whistle contour{contour ? ` · ${contour.n_points} pts · median ${contour.f0_median_hz?.toFixed(0) ?? "—"} Hz` : ""}
            </button>
          )}
        </div>
      )}

      {/* research DSP strip */}
      {research && showDsp && (
        <div className="mt-4 grid grid-cols-2 gap-x-8 gap-y-4 border-t border-hairline pt-4 lg:grid-cols-4">
          <div>
            <div className="label-caps mb-1">Bandpass (Hz)</div>
            <div className="flex items-center gap-2">
              <input type="number" className="w-20" value={bpLow} onChange={(e) => setBpLow(Number(e.target.value))} />
              <span className="text-secondary">–</span>
              <input type="number" className="w-24" value={bpHigh} onChange={(e) => setBpHigh(Number(e.target.value))} />
            </div>
            <p className="note mt-1">Zero-phase Butterworth (sosfiltfilt)</p>
          </div>
          <div>
            <div className="label-caps mb-1">Representation</div>
            <div className="flex gap-1.5">
              {(["logmel", "pcen", "stft"] as const).map((m) => (
                <button key={m} className={`pill ${mode === m ? "on" : ""}`} onClick={() => setMode(m)}>{m}</button>
              ))}
            </div>
          </div>
          <div>
            <div className="label-caps mb-1">FFT window</div>
            <select value={fft} onChange={(e) => setFft(Number(e.target.value))}>
              {[256, 512, 1024, 2048].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </div>
          <div>
            <div className="label-caps mb-1">Overlay</div>
            <button className={`pill ${gradcam ? "on" : ""}`} onClick={() => setGradcam(!gradcam)}>Grad-CAM saliency</button>
            <p className="note mt-1">Amber = where the CNN is looking</p>
          </div>
        </div>
      )}

      {/* whole-recording summary (always separate from the window verdict) */}
      {audio && (
        <div className="mt-6 border-t border-hairline pt-4">
          <div className="label-caps">Whole recording summary</div>
          <div className="mt-2 flex flex-wrap items-baseline gap-x-8 gap-y-2">
            <SummaryStat label="Duration" value={fmtDur(duration)} />
            <SummaryStat label="Size" value={fmtBytes(audio.size_bytes)} />
            <SummaryStat label="Native SR" value={`${(audio.sample_rate / 1000).toFixed(1)} kHz`} />
            <SummaryStat label="Dolphin moments" value={String(events.length)} />
            <SummaryStat label="Vocalisation" value={`${vocalSeconds.toFixed(1)} s`} />
            {topMoment && (
              <button className="primary-btn" onClick={() => {
                seekTo(topMoment.start_s);
                setViewport(topMoment.start_s, Math.min(topMoment.end_s + 4, duration));
              }}>
                Jump to Top Moment ({fmtClock(topMoment.start_s, 9999, duration)})
              </button>
            )}
          </div>
        </div>
      )}

      {/* verdict + moments */}
      <div className="mt-6 grid gap-8 lg:grid-cols-[1fr_340px]">
        <div>
          <div className="label-caps">
            {research ? "Selected window / moment" : "Selected window"}
            {resultWindow ? ` · ${fmtClock(resultWindow.start, 9999, duration)}–${fmtClock(resultWindow.end, 9999, duration)}` : ""}
          </div>
          {result ? (
            <>
              <div className={`mt-1 text-[26px] font-light ${result.abstained ? "text-amber" : ""}`}>
                {result.abstained
                  ? (research ? "ABSTAINED · Low confidence" : "Uncertain — mostly ocean noise here")
                  : `${plain?.[0] ?? result.label} Detected`}
              </div>
              <p className="mt-1 max-w-[560px] text-[13px] leading-relaxed text-secondary">
                {result.abstained
                  ? "The model isn't sure about this window, so we won't force a label."
                  : plain?.[1]}
              </p>
              <div className="mt-3 flex flex-wrap items-center gap-2">
                <button className="ghost-btn" onClick={() => {
                  if (IS_STATIC_DEMO && audio) {
                    const blob = buildClipBlob(audio.id, effectiveView.start, Math.min(effectiveView.end, effectiveView.start + 60), speed);
                    const a = document.createElement("a");
                    a.href = URL.createObjectURL(blob);
                    a.download = `clip_${effectiveView.start.toFixed(1)}_${effectiveView.end.toFixed(1)}.wav`;
                    a.click();
                    URL.revokeObjectURL(a.href);
                  } else if (clip) {
                    window.open(clip, "_blank");
                  }
                }}>Download Visible Clip (.wav)</button>
                {!IS_STATIC_DEMO && audio && (events.length > 0 || reviews.some((r) => r.verdict === "confirmed")) && (
                  <a
                    className="ghost-btn"
                    href={segmentsZipUrl(audio.id, {
                      jobId: scanJobId,
                      verifiedOnly: research && exportVerifiedOnly,
                      minConf: 0.55,
                      bpLow: bp.lo,
                      bpHigh: bp.hi,
                    })}
                    download="delphinus_segments.zip"
                  >
                    Export Segments (.zip)
                  </a>
                )}
                <button className="ghost-btn" onClick={() => download("lab_report.html", labHtml(), "text/html")}>Save Summary (.html)</button>
                {research && (
                  <>
                    <label className="flex items-center gap-1.5 text-[11px] text-secondary">
                      <input type="checkbox" checked={exportVerifiedOnly} onChange={(e) => setExportVerifiedOnly(e.target.checked)} />
                      Verified only
                    </label>
                    {IS_STATIC_DEMO ? (
                      <>
                        <button className="ghost-btn" onClick={() => audio && download("raven_selection_table.txt", buildRavenText(audio.id, false))}>Export Raven Pro (.txt)</button>
                        <button className="ghost-btn" onClick={() => audio && download("raven_verified.txt", buildRavenText(audio.id, true))}>Verified-only Raven</button>
                        <button className="ghost-btn" onClick={() => audio && download("audacity_labels.txt", buildAudacityText(audio.id, exportVerifiedOnly))}>Audacity Labels</button>
                      </>
                    ) : (
                      <>
                        <a className="ghost-btn" href={audio ? `/api/audio/${audio.id}/raven${scanJobId ? `?job_id=${scanJobId}` : ""}` : "#"}
                          download="raven_selection_table.txt">Export Raven Pro (.txt)</a>
                        <a className="ghost-btn" href={audio ? `/api/audio/${audio.id}/raven-verified` : "#"}
                          download="raven_verified.txt">Verified-only Raven</a>
                        <a className="ghost-btn" href={audio ? `/api/audio/${audio.id}/audacity?verified_only=true` : "#"}
                          download="audacity_labels.txt">Audacity Labels</a>
                      </>
                    )}
                    <button className="ghost-btn" onClick={() => download("events.json", JSON.stringify(events, null, 2), "application/json")}>Export JSON</button>
                  </>
                )}
              </div>
            </>
          ) : (
            <p className="note mt-2">
              {audio && zoomedOut
                ? "Zoomed out — click a dolphin moment (amber ticks) or zoom in to inspect a single call."
                : "Drop a recording or pick a sample — the selected-window verdict appears here."}
            </p>
          )}
          {research && result && (
            <div className="mt-4 grid grid-cols-4 gap-4">
              <Metric label="Confidence" value={`${(result.confidence * 100).toFixed(1)}%`} />
              <Metric label="Peak freq" value={result.peak_freq_hz ? `${(result.peak_freq_hz / 1000).toFixed(2)} kHz` : "—"} />
              <Metric label="Bandwidth" value={result.bandwidth_hz ? `${(result.bandwidth_hz / 1000).toFixed(2)} kHz` : "—"} />
              <Metric label="θ abstain" value="0.55" />
            </div>
          )}
          {research && result && (
            <div className="mt-4">
              <div className="label-caps">Class probabilities</div>
              {Object.entries(result.probs).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
                <div key={k} className="mt-1.5 flex items-center gap-3">
                  <span className="w-28 text-[12px] text-secondary">{k}</span>
                  <div className="h-[3px] flex-1 bg-hairline"><div className="h-full bg-signal" style={{ width: `${v * 100}%` }} /></div>
                  <span className="mono w-12 text-right text-[12px]">{(v * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div>
          <div className="flex items-center justify-between">
            <div className="label-caps">{research ? "Detected moments" : "Dolphin moments found"}</div>
            {events.length > 1 && (
              <button className="pill" onClick={() => setSortByConf((s) => !s)}>
                {sortByConf ? "Sorted by confidence" : "Sort by Confidence"}
              </button>
            )}
          </div>
          {events.length === 0 ? (
            <p className="note mt-2">No events above threshold yet — they appear live while scanning.</p>
          ) : (
            <ul className="mt-2 max-h-[420px] divide-y divide-hairline overflow-y-auto pr-1">
              {sortedEvents.map((e, i) => (
                <li key={i}>
                  <button className="w-full py-2 text-left hover:bg-surface"
                    onClick={() => {
                      seekTo(e.start_s);
                      setViewport(e.start_s, Math.min(e.end_s + 4, duration));
                    }}>
                    <span className="mono text-[12px]">{fmtClock(e.start_s, 9999, duration)}</span>{" · "}
                    <span className="text-[13px]">{e.what}</span>{" · "}
                    <span className="mono text-[12px] text-secondary">{e.confidence_pct >= 80 ? "High" : e.confidence_pct >= 60 ? "Medium" : "Low"} {e.confidence_pct}%</span>
                    {research && <span className="note block mono">{(e.peak_freq_hz / 1000).toFixed(2)} kHz peak</span>}
                  </button>
                  {research && (
                    <div className="flex items-center gap-1 pb-2 pl-1">
                      <button className="pill !py-0.5 !text-[11px]" onClick={() => reviewVerdict(e, i, "confirmed")}>✓ Verify</button>
                      <button className="pill !py-0.5 !text-[11px]" onClick={() => reviewVerdict(e, i, "rejected")}>✗ Reject</button>
                      {reviews.some((r) => r.verdict === "confirmed" && Math.abs((r.start_s ?? -1) - e.start_s) < 0.01) && (
                        <span className="note text-signal">verified ✓</span>
                      )}
                      {reviews.some((r) => r.verdict === "rejected" && Math.abs((r.start_s ?? -1) - e.start_s) < 0.01) && (
                        <span className="note text-amber">rejected</span>
                      )}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
          {research && reviews.length > 0 && (
            <div className="mt-3 border-t border-hairline pt-3">
              <div className="label-caps">Human review ({reviews.filter((r) => r.verdict === "confirmed").length} confirmed · {reviews.filter((r) => r.verdict === "rejected").length} rejected)</div>
              <button className="ghost-btn mt-2" onClick={doAdapt}>Adapt model on verified clips (≥4)</button>
              {adaptMsg && <p className="note mt-1">{adaptMsg}</p>}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function SummaryStat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="label-caps">{label}</div>
      <div className="metric-num text-[20px]">{value}</div>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="label-caps">{label}</div>
      <div className="metric-num">{value}</div>
    </div>
  );
}
