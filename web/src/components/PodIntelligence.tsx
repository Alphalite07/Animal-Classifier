import { useEffect, useRef, useState } from "react";
import {
  DEMO_ETHOGRAM_CSV,
  IS_STATIC_DEMO,
  buildClipBlob,
  clipUrl,
  comparePodPassports,
  fetchOceanStations,
  fetchPodCatalog,
  fetchPodIntelligence,
  fetchPodPassport,
  fetchSample,
  fmtClock,
  graphmlUrl,
  ravenV2Url,
  resynthesizeBrowserContour,
  resynthesizeUrl,
  runEthogramGrounding,
  savePodVoice,
  type AudioMeta,
  type PodIntelligencePayload,
  type PodVoiceCatalogEntry,
} from "../api";
import { buildBrowserGraphml, buildBrowserRavenV2 } from "../demo/browserPodIntelligence";

interface Props {
  audio: AudioMeta | null;
  research: boolean;
  onAdoptAudio: (meta: AudioMeta) => void;
  onJumpToSpectrogram: (startS: number, endS: number) => void;
}

const VOICE_COLORS: Record<string, string> = {
  Voice_A: "#F4F4F5",
  Voice_B: "#F59E0B",
  Voice_C: "#38BDF8",
  Voice_D: "#A78BFA",
  burst_pulse: "#FB7185",
  feeding_buzz: "#34D399",
  click_train: "#94A3B8",
  overlapping_chorus: "#FBBF24",
};

function colorFor(key: string): string {
  if (VOICE_COLORS[key]) return VOICE_COLORS[key];
  let h = 0;
  for (let i = 0; i < key.length; i++) h = (h * 31 + key.charCodeAt(i)) % 360;
  return `hsl(${h}, 70%, 70%)`;
}

const STATE_STYLES: Record<string, string> = {
  "Social Cohesion": "bg-zinc-200/80 text-zinc-950",
  Foraging: "bg-amber-400/90 text-zinc-950",
  "High-Arousal / Agonistic": "bg-rose-400/85 text-zinc-950",
  "Traveling / Scanning": "bg-sky-400/80 text-zinc-950",
  Quiet: "bg-zinc-800 text-zinc-400",
};

export default function PodIntelligence({ audio, research, onAdoptAudio, onJumpToSpectrogram }: Props) {
  const [intel, setIntel] = useState<PodIntelligencePayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [playSpeed, setPlaySpeed] = useState<1 | 0.25>(1);
  const [hoverDot, setHoverDot] = useState<string>("");
  const [catalog, setCatalog] = useState<PodVoiceCatalogEntry[]>([]);
  const [renameMap, setRenameMap] = useState<Record<string, string>>({});
  const [saveMsg, setSaveMsg] = useState("");
  const [ethoCsv, setEthoCsv] = useState(DEMO_ETHOGRAM_CSV);
  const [ethoRes, setEthoRes] = useState<Record<string, any> | null>(null);
  const [passportCmp, setPassportCmp] = useState<Record<string, any> | null>(null);
  const [oceanStations, setOceanStations] = useState<any[]>([]);

  useEffect(() => {
    if (research && oceanStations.length === 0) {
      fetchOceanStations().then(setOceanStations).catch(() => setOceanStations([]));
    }
  }, [research, oceanStations.length]);

  const playResynth = (startS: number, endS: number) => {
    if (!audio) return;
    try { audioElRef.current?.pause(); } catch { /* ignore */ }
    const url = IS_STATIC_DEMO
      ? URL.createObjectURL(resynthesizeBrowserContour(audio.id, startS, endS))
      : resynthesizeUrl(audio.id, startS, endS);
    const el = new Audio(url);
    audioElRef.current = el;
    void el.play().catch(() => {});
  };

  const handleRunEthogram = async (useDemo: boolean) => {
    if (!audio) return;
    try {
      const r = await runEthogramGrounding(audio.id, useDemo ? { preset: "demo" } : { csv: ethoCsv }, intel);
      setEthoRes(r);
    } catch (e) { setError(String(e)); }
  };

  const handleExportPassport = async () => {
    if (!audio) return;
    try {
      const p = await fetchPodPassport(audio.id, intel, audio.display_name ?? audio.name);
      downloadBlob("delphinus_pod.passport.json", JSON.stringify(p, null, 2), "application/json");
    } catch (e) { setError(String(e)); }
  };

  const handleDemoPassportCompare = async () => {
    if (!audio) return;
    try {
      const p1 = await fetchPodPassport(audio.id, intel, audio.display_name ?? audio.name);
      const p2 = { ...p1, deployment: { ...(p1.deployment ?? {}), name: `${p1.deployment?.name ?? "rec"} · Return Sighting` } };
      const cmp = await comparePodPassports([p1, p2]);
      setPassportCmp(cmp);
    } catch (e) { setError(String(e)); }
  };

  const atlasCanvasRef = useRef<HTMLCanvasElement>(null);
  const graphCanvasRef = useRef<HTMLCanvasElement>(null);
  const audioElRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    if (!audio?.id) { setIntel(null); return; }
    setLoading(true);
    setError("");
    fetchPodIntelligence(audio.id)
      .then((d) => { setIntel(d); setLoading(false); })
      .catch((e) => { setError(String(e)); setLoading(false); });
    fetchPodCatalog().then(setCatalog).catch(() => setCatalog([]));
  }, [audio?.id]);

  const loadPodPreset = async () => {
    setLoading(true);
    setError("");
    try {
      const meta = await fetchSample("pod_dialogue");
      onAdoptAudio(meta);
    } catch (e) {
      setError(String(e));
      setLoading(false);
    }
  };

  const playCall = (startS: number, endS: number) => {
    if (!audio) return;
    try { audioElRef.current?.pause(); } catch { /* ignore */ }
    const s = Math.max(0, startS - 0.1);
    const e = Math.min(audio.duration_s, endS + 0.15);
    let url: string;
    if (IS_STATIC_DEMO) {
      url = URL.createObjectURL(buildClipBlob(audio.id, s, e, playSpeed));
    } else {
      url = clipUrl(audio.id, { start: s, end: e, speed: playSpeed });
    }
    const el = new Audio(url);
    audioElRef.current = el;
    void el.play().catch(() => {});
  };

  // ---- Draw 2D Sound Atlas on HTML5 Canvas
  useEffect(() => {
    const canvas = atlasCanvasRef.current;
    if (!canvas || !intel) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const W = canvas.width;
    const H = canvas.height;
    ctx.fillStyle = "#09090B";
    ctx.fillRect(0, 0, W, H);

    // Subtle hairline grid
    ctx.strokeStyle = "#1E1E22";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(W / 2, 16); ctx.lineTo(W / 2, H - 24);
    ctx.moveTo(24, H / 2); ctx.lineTo(W - 16, H / 2);
    ctx.stroke();

    const pts = intel.atlas;
    if (!pts.length) {
      ctx.fillStyle = "#71717A";
      ctx.font = "12px monospace";
      ctx.fillText("No vocalizations detected to project.", 24, H / 2);
      return;
    }

    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const xMin = Math.min(...xs), xMax = Math.max(...xs);
    const yMin = Math.min(...ys), yMax = Math.max(...ys);
    const dx = Math.max(1e-3, xMax - xMin);
    const dy = Math.max(1e-3, yMax - yMin);

    const pad = 34;
    for (const p of pts) {
      const cx = pad + ((p.x - xMin) / dx) * (W - 2 * pad);
      const cy = H - pad - ((p.y - yMin) / dy) * (H - 2 * pad);
      ctx.beginPath();
      ctx.arc(cx, cy, p.novelty_score > 0.75 ? 6.5 : 5, 0, Math.PI * 2);
      ctx.fillStyle = colorFor(p.voice_id);
      ctx.fill();
      ctx.strokeStyle = "#09090B";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    ctx.fillStyle = "#71717A";
    ctx.font = "11px monospace";
    const evr = intel.atlas_explained_variance ?? [0, 0];
    ctx.fillText(`PC1 (${Math.round(evr[0] * 100)}%)`, W - 86, H - 8);
    ctx.fillText(`PC2 (${Math.round(evr[1] * 100)}%)`, 8, 14);
  }, [intel]);

  // ---- Draw Directed Social Interaction Graph (Research Mode)
  useEffect(() => {
    const canvas = graphCanvasRef.current;
    if (!canvas || !intel || !research) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const W = canvas.width;
    const H = canvas.height;
    ctx.fillStyle = "#09090B";
    ctx.fillRect(0, 0, W, H);

    const { nodes, edges } = intel.conversations.graph;
    if (!nodes.length) return;
    const cx = W / 2, cy = H / 2;
    const R = Math.min(W, H) * 0.34;
    const pos = new Map<string, [number, number]>();
    nodes.forEach((n, i) => {
      const ang = (2 * Math.PI * i) / nodes.length - Math.PI / 2;
      pos.set(n.id, [cx + R * Math.cos(ang), cy + R * Math.sin(ang)]);
    });

    // Directed edges
    for (const e of edges) {
      const p1 = pos.get(e.source);
      const p2 = pos.get(e.target);
      if (!p1 || !p2) continue;
      ctx.strokeStyle = e.vocal_copies > 0 ? "#F59E0B" : "#52525B";
      ctx.lineWidth = Math.min(4, 1 + e.count * 0.6);
      ctx.beginPath();
      if (e.source === e.target) {
        ctx.arc(p1[0] + 18, p1[1] - 18, 14, 0, Math.PI * 2);
      } else {
        ctx.moveTo(p1[0], p1[1]);
        ctx.lineTo(p2[0], p2[1]);
      }
      ctx.stroke();
    }

    // Nodes
    for (const n of nodes) {
      const p = pos.get(n.id);
      if (!p) continue;
      const r = Math.min(20, 10 + n.count * 1.4);
      ctx.beginPath();
      ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
      ctx.fillStyle = colorFor(n.id);
      ctx.fill();
      ctx.fillStyle = "#F4F4F5";
      ctx.font = "11px monospace";
      ctx.textAlign = "center";
      ctx.fillText(`${n.label} (${n.count})`, p[0], p[1] + r + 14);
    }
    ctx.textAlign = "left";
  }, [intel, research]);

  const handleAtlasPointer = (e: React.MouseEvent<HTMLCanvasElement>, click: boolean) => {
    if (!intel || !atlasCanvasRef.current || !intel.atlas.length) return;
    const rect = atlasCanvasRef.current.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * atlasCanvasRef.current.width;
    const my = ((e.clientY - rect.top) / rect.height) * atlasCanvasRef.current.height;
    const W = atlasCanvasRef.current.width;
    const H = atlasCanvasRef.current.height;
    const pts = intel.atlas;
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
    const xMin = Math.min(...xs), xMax = Math.max(...xs);
    const yMin = Math.min(...ys), yMax = Math.max(...ys);
    const dx = Math.max(1e-3, xMax - xMin), dy = Math.max(1e-3, yMax - yMin);
    const pad = 34;

    let best = null as (typeof pts)[number] | null;
    let bestD = 18;
    for (const p of pts) {
      const cx = pad + ((p.x - xMin) / dx) * (W - 2 * pad);
      const cy = H - pad - ((p.y - yMin) / dy) * (H - 2 * pad);
      const d = Math.hypot(mx - cx, my - cy);
      if (d < bestD) { bestD = d; best = p; }
    }
    if (best) {
      setHoverDot(`${best.voice_id} · ${best.plain_name} · ${fmtClock(best.start_s, 10, intel.duration_s)} · ${(best.f_peak_hz / 1000).toFixed(1)} kHz`);
      if (click) playCall(best.start_s, best.end_s);
    } else if (!click) {
      setHoverDot("");
    }
  };

  const downloadBlob = (name: string, text: string, mime = "text/plain") => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: mime }));
    a.download = name;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const handleSaveVoice = async (voiceId: string, templateContour: number[]) => {
    const newName = (renameMap[voiceId] || "").trim();
    if (!newName) return;
    setSaveMsg("Saving…");
    try {
      await savePodVoice({ name: newName, template_contour: templateContour, source_audio: audio?.name ?? "" });
      const updated = await fetchPodCatalog();
      setCatalog(updated);
      if (audio?.id) {
        const refreshed = await fetchPodIntelligence(audio.id, true);
        setIntel(refreshed);
      }
      setSaveMsg(`Saved "${newName}" to Pod Voice Catalog.`);
    } catch (e) {
      setSaveMsg(String(e));
    }
  };

  if (!audio) {
    return (
      <div className="rounded-lg border border-hairline bg-surface p-8 text-center">
        <div className="label-caps">DELPHINUS v2.0.0 · Pod Intelligence Lab</div>
        <h2 className="mt-2 text-[22px] font-light text-ink">
          Individual voice discovery, turn-taking statistics &amp; bioacoustic syntax
        </h2>
        <p className="note mx-auto mt-2 max-w-xl">
          Load any hydrophone recording in <strong>Listen &amp; Detect</strong>, or launch the built-in
          18-second <strong>Multi-Voice Pod Dialogue</strong> (3 SIGID signature whistles, vocal copying,
          a burst-pulse squawk, and a terminal feeding buzz) in one click.
        </p>
        <div className="mt-5 flex justify-center gap-3">
          <button className="primary-btn" onClick={() => void loadPodPreset()} disabled={loading}>
            {loading ? "Synthesizing…" : "Load Multi-Voice Pod Dialogue (18 s)"}
          </button>
        </div>
        {error && <p className="note mt-3 text-amber">{error}</p>}
      </div>
    );
  }

  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="label-caps">Pod Intelligence · {audio.display_name ?? audio.name}</div>
          <h2 className="mt-1 text-[20px] font-light text-ink">
            {loading ? "Analyzing pod vocalizations…" : intel?.summary ?? "—"}
          </h2>
          <p className="note mt-1">
            {intel?.scope_note ?? "Literature-grounded acoustic correlates — not literal English translation."}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button className="ghost-btn" onClick={() => void loadPodPreset()}>Load Pod Dialogue (18 s)</button>
          <div className="flex rounded-full border border-hairline p-0.5">
            <button className={`pill !border-0 ${playSpeed === 1 ? "on" : ""}`} onClick={() => setPlaySpeed(1)}>1× Play</button>
            <button className={`pill !border-0 ${playSpeed === 0.25 ? "on" : ""}`} onClick={() => setPlaySpeed(0.25)}>0.25× Slow</button>
          </div>
        </div>
      </div>

      {error && <p className="note mt-3 text-amber">{error}</p>}

      {intel && (
        <>
          {/* Behavioral Context Ribbon */}
          <div className="mt-6 border-t border-hairline pt-4">
            <div className="flex items-center justify-between">
              <div className="label-caps">Behavioral Context Timeline ({intel.context.window_s} s windows)</div>
              <span className="note">Primary: <span className="text-ink">{intel.context.primary_context}</span></span>
            </div>
            <div className="mt-2 flex h-7 w-full overflow-hidden rounded border border-hairline">
              {intel.context.segments.map((seg, i) => {
                const pct = ((seg.end_s - seg.start_s) / Math.max(1, intel.duration_s)) * 100;
                return (
                  <button
                    key={i}
                    style={{ width: `${Math.max(4, pct)}%` }}
                    title={`${seg.start_s}s–${seg.end_s}s: ${seg.state} (${seg.rationale})`}
                    onClick={() => playCall(seg.start_s, seg.end_s)}
                    className={`truncate border-r border-carbon/50 px-1.5 text-[11px] font-medium ${STATE_STYLES[seg.state] ?? "bg-zinc-800 text-zinc-200"}`}
                  >
                    {seg.state}
                  </button>
                );
              })}
            </div>
          </div>

          {/* 5-Class Repertoire Strip */}
          <div className="mt-4 flex flex-wrap gap-2">
            {Object.entries(intel.repertoire_counts).map(([k, v]) => (
              <span key={k} className="pill">
                <span className="mr-1.5 inline-block h-2 w-2 rounded-full" style={{ background: colorFor(k) }} />
                {k.replace(/_/g, " ")} · {v}
              </span>
            ))}
            <span className="pill">Min Pod Size: {intel.sigid.min_pod_size}</span>
            <span className="pill">Vocal Copies: {intel.conversations.n_vocal_copies}</span>
          </div>

          {/* Simple + Research Core: Interactive 2D Sound Atlas + Pod Conversation Feed */}
          <div className="mt-6 grid gap-6 lg:grid-cols-[1.15fr_1fr]">
            <div>
              <div className="flex items-center justify-between">
                <div className="label-caps">2D Vocal Repertoire Sound Atlas (PCA)</div>
                <span className="note">Click any dot to listen ({playSpeed}×)</span>
              </div>
              <canvas
                ref={atlasCanvasRef}
                width={560}
                height={300}
                className="mt-2 w-full cursor-pointer rounded border border-hairline"
                onMouseMove={(e) => handleAtlasPointer(e, false)}
                onClick={(e) => handleAtlasPointer(e, true)}
                aria-label="2D Vocal Repertoire Sound Atlas"
              />
              <p className="note mono mt-1.5 min-h-[18px]">
                {hoverDot || "Hover any vocalization dot to inspect voice ID, frequency, and timestamp."}
              </p>
            </div>

            <div>
              <div className="flex items-center justify-between">
                <div className="label-caps">Pod Conversation Feed ({intel.conversations.transcript.length} calls)</div>
                <span className="note">Click row to play</span>
              </div>
              <ul className="mt-2 max-h-[300px] divide-y divide-hairline overflow-y-auto rounded border border-hairline bg-surface/40 px-3">
                {intel.conversations.transcript.map((row, idx) => (
                  <li key={idx} className="py-2">
                    <div className="flex items-center justify-between gap-2">
                      <button
                        className="flex items-center gap-2 text-left hover:text-signal"
                        onClick={() => playCall(row.start_s, row.end_s)}
                      >
                        <span className="inline-block h-2 w-2 shrink-0 rounded-full" style={{ background: colorFor(row.voice_id) }} />
                        <span className="mono text-[11px] text-secondary">{fmtClock(row.start_s, 10, intel.duration_s)}</span>
                        <span className="text-[12px] font-medium text-ink">{row.voice_id}</span>
                        <span className="text-[11px] text-secondary">· {row.plain_name}</span>
                      </button>
                      <div className="flex items-center gap-1">
                        {row.call_type === "tonal_whistle" && (
                          <button
                            className="pill !py-0.5 !text-[10px]"
                            title="Pure-contour FM resynthesis (verification only — never broadcast to wild cetaceans)"
                            onClick={() => playResynth(row.start_s, row.end_s)}
                          >
                            FM A/B
                          </button>
                        )}
                        <button
                          className="pill !py-0.5 !text-[10px]"
                          onClick={() => onJumpToSpectrogram(row.start_s, row.end_s)}
                        >
                          Spectrogram
                        </button>
                      </div>
                    </div>
                    <p className="mono mt-0.5 text-[11px] text-secondary">{row.evidence}</p>
                    {research && <p className="mt-0.5 text-[11px] text-muted">{row.literature_cue} ({row.citation})</p>}
                  </li>
                ))}
              </ul>
            </div>
          </div>

          {/* Research Mode: Full Bioacoustic Communication Lab */}
          {research && (
            <div className="mt-8 space-y-8 border-t border-hairline pt-6">
              {/* Export bar */}
              <div className="flex flex-wrap items-center gap-2">
                <span className="label-caps mr-2">Research Exports</span>
                {IS_STATIC_DEMO ? (
                  <>
                    <button className="ghost-btn" onClick={() => downloadBlob("delphinus_pod_social.graphml", buildBrowserGraphml(intel), "application/xml")}>
                      Export GraphML (.graphml)
                    </button>
                    <button className="ghost-btn" onClick={() => downloadBlob("raven_v2_pod_table.txt", buildBrowserRavenV2(intel))}>
                      Export Enriched Raven Pro (.txt)
                    </button>
                  </>
                ) : (
                  <>
                    <a className="ghost-btn" href={graphmlUrl(audio.id)} download="delphinus_pod_social.graphml">Export GraphML (.graphml)</a>
                    <a className="ghost-btn" href={ravenV2Url(audio.id)} download="raven_v2_pod_table.txt">Export Enriched Raven Pro (.txt)</a>
                  </>
                )}
                <button className="ghost-btn" onClick={() => void handleExportPassport()}>
                  Export Pod Passport (.passport.json)
                </button>
                <button className="ghost-btn" onClick={() => downloadBlob("pod_intelligence.json", JSON.stringify(intel, null, 2), "application/json")}>
                  Export Pod JSON
                </button>
              </div>

              {/* SIGID Voice Catalog + Social Network Graph */}
              <div className="grid gap-6 lg:grid-cols-2">
                <div>
                  <div className="label-caps">SIGID Signature Whistle Discovery &amp; Pod Catalog</div>
                  <p className="note mt-1">{intel.sigid.citation}</p>
                  <ul className="mt-2 divide-y divide-hairline rounded border border-hairline bg-surface/40 px-3">
                    {intel.sigid.voices.map((v) => (
                      <li key={v.voice_id} className="py-2.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="flex items-center gap-2 text-[13px] font-medium text-ink">
                            <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: colorFor(v.voice_id) }} />
                            {v.voice_id}
                            <span className={`pill !py-0.5 !text-[10px] ${v.is_sigid ? "on" : ""}`}>{v.status}</span>
                          </span>
                          <span className="mono text-[11px] text-secondary">n={v.count} · DTW sim {v.mean_similarity.toFixed(2)}</span>
                        </div>
                        <div className="mt-2 flex items-center gap-2">
                          <input
                            type="text"
                            placeholder={`Name ${v.voice_id} (e.g. Nautilus)…`}
                            value={renameMap[v.voice_id] ?? ""}
                            onChange={(e) => setRenameMap((m) => ({ ...m, [v.voice_id]: e.target.value }))}
                            className="flex-1 text-[12px]"
                          />
                          <button className="pill" onClick={() => void handleSaveVoice(v.voice_id, v.template_contour)}>Save to Catalog</button>
                        </div>
                      </li>
                    ))}
                  </ul>
                  {saveMsg && <p className="note mt-1.5 text-signal">{saveMsg}</p>}
                  {catalog.length > 0 && (
                    <p className="note mt-2">Saved catalog voices ({catalog.length}): {catalog.map((c) => c.name).join(", ")}</p>
                  )}
                </div>

                <div>
                  <div className="label-caps">Directed Social Interaction Graph &amp; Permutation Test</div>
                  <canvas
                    ref={graphCanvasRef}
                    width={460}
                    height={230}
                    className="mt-2 w-full rounded border border-hairline"
                    aria-label="Directed Social Interaction Graph"
                  />
                  <div className="mt-2 grid grid-cols-4 gap-2 text-center">
                    <div className="rounded border border-hairline p-2">
                      <div className="label-caps">Observed</div>
                      <div className="mono text-[14px] text-ink">{intel.conversations.permutation_test.observed_exchanges}</div>
                    </div>
                    <div className="rounded border border-hairline p-2">
                      <div className="label-caps">Null Mean</div>
                      <div className="mono text-[14px] text-secondary">{intel.conversations.permutation_test.null_mean.toFixed(2)}</div>
                    </div>
                    <div className="rounded border border-hairline p-2">
                      <div className="label-caps">z-score</div>
                      <div className="mono text-[14px] text-ink">{intel.conversations.permutation_test.z_score.toFixed(2)}</div>
                    </div>
                    <div className="rounded border border-hairline p-2">
                      <div className="label-caps">p-value</div>
                      <div className={`mono text-[14px] ${intel.conversations.permutation_test.significant_005 ? "text-amber font-semibold" : "text-secondary"}`}>
                        {intel.conversations.permutation_test.p_value.toFixed(4)}
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Information Theory, Markov Heatmap, Zipf & Novelty */}
              <div className="grid gap-6 lg:grid-cols-2">
                <div>
                  <div className="label-caps">Bioacoustic Syntax &amp; Information Theory</div>
                  <div className="mt-2 grid grid-cols-3 gap-2">
                    <div className="rounded border border-hairline p-2.5">
                      <div className="label-caps">Unigram H₁</div>
                      <div className="mono text-[16px] text-ink">{intel.syntax.h1_bits.toFixed(3)} bits</div>
                    </div>
                    <div className="rounded border border-hairline p-2.5">
                      <div className="label-caps">Cond. Rate H₂</div>
                      <div className="mono text-[16px] text-ink">{intel.syntax.h2_bits.toFixed(3)} bits</div>
                    </div>
                    <div className="rounded border border-hairline p-2.5">
                      <div className="label-caps">Redundancy</div>
                      <div className="mono text-[16px] text-amber">{(intel.syntax.redundancy * 100).toFixed(1)}%</div>
                    </div>
                  </div>
                  {intel.syntax.markov.labels.length > 0 && (
                    <div className="mt-3 overflow-x-auto">
                      <div className="label-caps mb-1">Markov Transition Matrix P(next | prev)</div>
                      <table className="bench text-[11px]">
                        <thead>
                          <tr>
                            <th>From \ To</th>
                            {intel.syntax.markov.labels.map((l) => <th key={l} className="text-right">{l}</th>)}
                          </tr>
                        </thead>
                        <tbody>
                          {intel.syntax.markov.labels.map((rowLab, i) => (
                            <tr key={rowLab}>
                              <td className="mono">{rowLab}</td>
                              {intel.syntax.markov.matrix[i].map((val, j) => (
                                <td key={j} className="mono text-right" style={{ background: `rgba(245,158,11,${val * 0.35})` }}>
                                  {val.toFixed(2)}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                <div>
                  <div className="label-caps">Zipf Rank–Frequency &amp; Novelty Outliers</div>
                  <svg viewBox="0 0 380 140" className="mt-2 w-full rounded border border-hairline bg-carbon" role="img" aria-label="Zipf rank frequency plot">
                    <text x={12} y={18} fill="#71717A" fontSize={10} fontFamily="monospace">
                      Zipf rank-frequency (slope = {intel.syntax.zipf.slope.toFixed(2)})
                    </text>
                    {intel.syntax.zipf.counts.map((c, idx) => {
                      const maxC = Math.max(1, ...intel.syntax.zipf.counts);
                      const bw = Math.max(16, Math.floor(320 / Math.max(1, intel.syntax.zipf.counts.length)) - 6);
                      const x = 24 + idx * (bw + 6);
                      const h = (c / maxC) * 84;
                      return (
                        <g key={idx}>
                          <rect x={x} y={115 - h} width={bw} height={h} fill="#F59E0B" fillOpacity={0.85} rx={2} />
                          <text x={x + bw / 2} y={130} fill="#A1A1AA" fontSize={9} textAnchor="middle" fontFamily="monospace">
                            #{idx + 1}
                          </text>
                        </g>
                      );
                    })}
                  </svg>

                  <div className="label-caps mt-4">Top Novel / Unusual Calls</div>
                  <ul className="mt-1 divide-y divide-hairline">
                    {intel.novel_calls.slice(0, 4).map((nc) => (
                      <li key={nc.event_id} className="flex items-center justify-between py-1.5 text-[12px]">
                        <button className="text-left hover:text-signal" onClick={() => playCall(nc.start_s, nc.end_s)}>
                          <span className="mono text-secondary">{fmtClock(nc.start_s, 10, intel.duration_s)}</span> · {nc.voice_id} ({nc.plain_name})
                        </button>
                        <span className="mono text-amber">novelty {nc.novelty_score.toFixed(2)}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              {/* Language Laws (Zipf Brevity, Menzerath-Altmann, Sainburg MI Decay) */}
              <div className="grid gap-6 border-t border-hairline pt-6 lg:grid-cols-3">
                <div className="rounded border border-hairline bg-surface/40 p-3">
                  <div className="label-caps">Zipf&apos;s Law of Brevity</div>
                  <div className="mono mt-1.5 text-[15px] text-ink">
                    ρ = {intel.syntax.zipf_brevity?.spearman_rho?.toFixed(3) ?? "—"} · p = {intel.syntax.zipf_brevity?.p_value?.toFixed(3) ?? "—"}
                  </div>
                  <p className="note mt-1">{intel.syntax.zipf_brevity?.note ?? "Tests whether higher-frequency vocal types have shorter mean duration."}</p>
                </div>
                <div className="rounded border border-hairline bg-surface/40 p-3">
                  <div className="label-caps">Menzerath–Altmann Law</div>
                  <div className="mono mt-1.5 text-[15px] text-ink">
                    slope = {intel.syntax.menzerath_altmann?.power_slope?.toFixed(3) ?? "—"} · bouts = {intel.syntax.menzerath_altmann?.n_bouts ?? "—"}
                  </div>
                  <p className="note mt-1">{intel.syntax.menzerath_altmann?.note ?? "Bout length (tokens) vs. mean constituent call duration."}</p>
                </div>
                <div className="rounded border border-hairline bg-surface/40 p-3">
                  <div className="label-caps">Sainburg I(lag) MI Decay</div>
                  <div className="mono mt-1.5 text-[13px] text-amber">
                    Preferred: {intel.syntax.mi_decay?.fits?.preferred_model ?? "exploratory"} · Exp AIC {intel.syntax.mi_decay?.fits?.exponential?.aic ?? "—"} vs Pow {intel.syntax.mi_decay?.fits?.power_law?.aic ?? "—"}
                  </div>
                  <p className="note mt-1">{intel.syntax.mi_decay?.sample_size_warning ?? "Bias-corrected MI decay comparing Markov exponential vs. power-law structure."}</p>
                </div>
              </div>

              {/* Ethogram Semantic Grounding + Pod Passport Comparator + Open-Ocean Stations */}
              <div className="grid gap-6 border-t border-hairline pt-6 lg:grid-cols-2">
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <div className="label-caps">Ethogram Semantic Grounding (MI &amp; Lift)</div>
                    <div className="flex gap-1.5">
                      <button className="pill" onClick={() => void handleRunEthogram(true)}>Run Demo Ethogram</button>
                      <button className="pill" onClick={() => void handleRunEthogram(false)}>Run Custom CSV</button>
                    </div>
                  </div>
                  <textarea
                    rows={4}
                    value={ethoCsv}
                    onChange={(e) => setEthoCsv(e.target.value)}
                    aria-label="Ethogram CSV"
                    className="mono mt-2 w-full rounded border border-hairline bg-carbon p-2 text-[11px] text-secondary"
                  />
                  {ethoRes && (
                    <div className="mt-2 rounded border border-hairline bg-surface/40 p-2.5 text-[11px]">
                      <div className="mono text-ink">
                        Aligned: {ethoRes.n_aligned_calls} calls · I(Motif; Behavior) = {ethoRes.mutual_information_bits} bits · global p = {ethoRes.global_p_value}
                      </div>
                      <ul className="mt-1.5 divide-y divide-hairline">
                        {(ethoRes.associations ?? []).slice(0, 5).map((a: any, i: number) => (
                          <li key={i} className="flex justify-between py-1 mono text-secondary">
                            <span>{a.motif} ↔ {a.behavior} (n={a.count})</span>
                            <span>lift {a.lift}× · p={a.p_value} · q={a.q_value_fdr}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>

                <div className="space-y-4">
                  <div>
                    <div className="flex items-center justify-between">
                      <div className="label-caps">Decentralized Pod Passports (&lt;25 KB, Zero Audio)</div>
                      <button className="pill" onClick={() => void handleDemoPassportCompare()}>Compare Passports</button>
                    </div>
                    {passportCmp && (
                      <div className="mt-2 rounded border border-hairline bg-surface/40 p-2.5 text-[11px] mono text-secondary">
                        <div>Re-ID Matches: <span className="text-amber">{passportCmp.n_reid_matches}</span> · Dialect Distance: {JSON.stringify(passportCmp.dialect_distance_matrix)}</div>
                      </div>
                    )}
                  </div>

                  <div>
                    <div className="label-caps">Public Open-Ocean AWS S3 Hydrophone Stations</div>
                    <ul className="mt-1.5 divide-y divide-hairline rounded border border-hairline bg-surface/40 px-3">
                      {oceanStations.map((st) => (
                        <li key={st.id} className="flex items-center justify-between gap-2 py-2 text-[11px]">
                          <div>
                            <div className="font-medium text-ink">{st.name}</div>
                            <div className="mono text-secondary">{st.region} · {(st.sample_rate_hz / 1000).toFixed(0)} kHz</div>
                          </div>
                          <a className="pill !py-0.5 !text-[10px]" href={st.docs_url} target="_blank" rel="noreferrer">Open Data ↗</a>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
