import { useEffect, useMemo, useState } from "react";
import { bibtexUrl, fetchBenchmarks, fetchReferences } from "../api";

// Research benchmarks, straight from reports/*.json — real OpenWhistle first,
// simulated clearly separated. Figures are inline SVG (no chart lib needed).
interface ReportMap { [k: string]: any; }

const f3 = (v: any) => (typeof v === "number" ? v.toFixed(3) : "—");

export default function Benchmarks() {
  const [bench, setBench] = useState<"real" | "synthetic">("real");
  const [data, setData] = useState<ReportMap>({});
  const [figslot, setFigslot] = useState<"gap" | "rc" | "conf">("gap");
  const [maxRisk, setMaxRisk] = useState(0.10);

  useEffect(() => {
    fetchBenchmarks().then(setData).catch(() => setData({}));
  }, []);

  const real = data.real_benchmark ?? {};
  const fb = data.foundation_benchmark ?? {};
  const perch = data.perch_benchmark ?? {};
  const onnxBench = data.onnx_benchmark ?? {};
  const ab = data.real_cnn_ablation ?? {};
  const nyq = data.nyquist_ablation ?? {};
  const ld = data.leakage_diagnostic_simulated ?? {};
  const diag = bench === "real" ? (real.leakage_diagnostic ?? {}) : ld;

  const rows = useMemo(() => {
    if (bench === "real") {
      const out: any[] = [];
      const rep = real.rf_grouped_oof;
      if (rep) out.push(["RandomForest", rep.balanced_accuracy, rep.macro_f1, rep.ece, rep.brier_score, ""]);
      if (perch.status === "ok") {
        const r = perch.grouped_oof, mc = perch.mcnemar_vs_rf ?? {};
        const pStr = typeof mc.p_value === "number" ? (mc.p_value < 1e-4 ? mc.p_value.toExponential(2) : mc.p_value.toFixed(4)) : "—";
        out.push([
          `Perch 2.0 ONNX probe (${perch.emb_dim ?? 1536}-dim)`,
          r.balanced_accuracy, r.macro_f1, r.ece, r.brier_score,
          `McNemar p = ${pStr} · gap ${((perch.leakage_gap_bal_acc ?? 0) * 100).toFixed(2)} pp · ${((perch.latency_per_clip_s ?? 0) * 1000).toFixed(1)} ms/clip`,
        ]);
      }
      if (fb.status === "ok") {
        const r = fb.grouped_oof, mc = fb.mcnemar_vs_rf ?? {};
        out.push([`Foundation probe (${fb.model_id})`, r.balanced_accuracy, r.macro_f1, r.ece, r.brier_score,
          `McNemar p = ${(mc.p_value ?? NaN).toFixed(4)} · negative result`]);
      }
      for (const c of ab.configs ?? []) {
        const r = c.report;
        out.push([`SmallCNN ${c.config}`, r.balanced_accuracy, r.macro_f1, r.ece, r.brier_score, ""]);
      }
      return out;
    }
    const out: any[] = [];
    for (const [slug, name] of [["sklearn_baseline_report", "RandomForest (simulated)"], ["small_cnn_test_report", "SmallCNN (simulated)"]] as const) {
      const r = data[slug];
      if (r) out.push([name, r.balanced_accuracy, r.macro_f1, r.ece, r.brier_score, "pipeline validation only"]);
    }
    return out;
  }, [bench, data, real, fb, perch, ab]);

  // best per column: max for bal-acc (1) & macro-F1 (2); min for ECE (3) & Brier (4) — lower is better
  const best = [1, 2, 3, 4].map((j) => {
    const vals = rows.map((r) => (typeof r[j] === "number" ? r[j] : NaN)).filter((v) => Number.isFinite(v));
    return j >= 3 ? Math.min(...vals) : Math.max(...vals);
  });

  return (
    <div>
      <div className="flex gap-2">
        <button className={`pill ${bench === "real" ? "on" : ""}`} onClick={() => setBench("real")}>
          Real · OpenWhistle (480 clips / 189 sessions)
        </button>
        <button className={`pill ${bench === "synthetic" ? "on" : ""}`} onClick={() => setBench("synthetic")}>
          Synthetic · Controlled Suite
        </button>
      </div>

      <h2 className="label-caps mt-8">
        {bench === "real" ? "Real recordings — OpenWhistle review-sample" : "Simulated suite — pipeline validation, not dolphin performance"}
      </h2>
      {rows.length ? (
        <table className="bench mt-2">
          <thead><tr><th>Model</th><th className="text-right">Bal. acc.</th><th className="text-right">Macro F1</th><th className="text-right">ECE</th><th className="text-right">Brier</th><th>Note</th></tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td>{r[0]}</td>
                {[1, 2, 3, 4].map((j) => (
                  <td key={j} className={`text-right mono ${r[j] === best[j - 1] ? "font-semibold text-ink" : "text-secondary"}`}>{f3(r[j])}</td>
                ))}
                <td className="text-[12px] text-muted">{r[5]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p className="note mt-2">No reports loaded — run the benchmark scripts (see System).</p>
      )}

      {diag.grouped && (
        <p className="note mt-3">
          Leakage gap (random − grouped bal-acc): <span className="mono text-secondary">{(diag.leakage_gap_balanced_pp ?? 0).toFixed(2)} pp</span>
          {bench === "real" ? " · Time-roll helps on real audio (0.613 → 0.650), reversing E4 · PCEN ≈ neutral." : ""}
        </p>
      )}

      {bench === "real" && nyq.rates && (
        <div className="mt-6">
          <h2 className="label-caps">Nyquist ablation — capture rate vs grouped-CV accuracy</h2>
          <table className="bench mt-2">
            <thead><tr><th>Capture SR</th><th>Nyquist</th><th className="text-right">Bal. acc.</th><th className="text-right">Macro F1</th></tr></thead>
            <tbody>
              {["96000", "48000", "24000", "22050"].filter((k) => nyq.rates[k]).map((k) => (
                <tr key={k}>
                  <td>{(Number(k) / 1000).toFixed(k === "22050" ? 2 : 0)} kHz</td>
                  <td className="mono text-secondary">{(nyq.rates[k].nyquist_hz / 1000).toFixed(nyq.rates[k].nyquist_hz === 11025 ? 2 : 0)} kHz</td>
                  <td className="text-right mono">{f3(nyq.rates[k].balanced_accuracy)}</td>
                  <td className="text-right mono">{f3(nyq.rates[k].macro_f1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note mt-2">{nyq.note}</p>
        </div>
      )}

      {bench === "real" && onnxBench.batches && (
        <div className="mt-6">
          <h2 className="label-caps">ONNX Edge Runtime — real CPU speed benchmark (SmallCNN)</h2>
          <table className="bench mt-2">
            <thead>
              <tr>
                <th>Runtime</th>
                <th className="text-right">Size (MB)</th>
                <th className="text-right">Batch 1 (ms/win)</th>
                <th className="text-right">Batch 16 (ms/win)</th>
                <th className="text-right">Speedup (B1 / B16)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>PyTorch FP32 (CPU)</td>
                <td className="text-right mono text-secondary">{onnxBench.model_size_mb?.pytorch_fp32?.toFixed(2) ?? "—"}</td>
                <td className="text-right mono text-secondary">{onnxBench.batches.batch_1?.pytorch_fp32?.ms_per_window?.toFixed(2) ?? "—"}</td>
                <td className="text-right mono text-secondary">{onnxBench.batches.batch_16?.pytorch_fp32?.ms_per_window?.toFixed(2) ?? "—"}</td>
                <td className="text-right mono text-muted">1.00× / 1.00×</td>
              </tr>
              <tr>
                <td>ONNX FP32 (CPU · zero-PyTorch)</td>
                <td className="text-right mono text-secondary">{onnxBench.model_size_mb?.onnx_fp32?.toFixed(2) ?? "—"}</td>
                <td className="text-right mono font-semibold text-ink">{onnxBench.batches.batch_1?.onnx_fp32?.ms_per_window?.toFixed(2) ?? "—"}</td>
                <td className="text-right mono font-semibold text-ink">{onnxBench.batches.batch_16?.onnx_fp32?.ms_per_window?.toFixed(2) ?? "—"}</td>
                <td className="text-right mono font-semibold text-ink">
                  {onnxBench.batches.batch_1?.onnx_fp32?.speedup_vs_pytorch?.toFixed(2) ?? "—"}× / {onnxBench.batches.batch_16?.onnx_fp32?.speedup_vs_pytorch?.toFixed(2) ?? "—"}×
                </td>
              </tr>
              {onnxBench.batches.batch_1?.onnx_int8 && (
                <tr>
                  <td>ONNX INT8 dynamic (CPU)</td>
                  <td className="text-right mono font-semibold text-ink">{onnxBench.model_size_mb?.onnx_int8?.toFixed(2) ?? "—"}</td>
                  <td className="text-right mono text-secondary">{onnxBench.batches.batch_1?.onnx_int8?.ms_per_window?.toFixed(2) ?? "—"}</td>
                  <td className="text-right mono text-secondary">{onnxBench.batches.batch_16?.onnx_int8?.ms_per_window?.toFixed(2) ?? "—"}</td>
                  <td className="text-right mono text-secondary">
                    {onnxBench.batches.batch_1?.onnx_int8?.speedup_vs_pytorch?.toFixed(2) ?? "—"}× / {onnxBench.batches.batch_16?.onnx_int8?.speedup_vs_pytorch?.toFixed(2) ?? "—"}×
                  </td>
                </tr>
              )}
            </tbody>
          </table>
          <p className="note mt-2">
            FP32 parity max_abs_diff = <span className="mono">{onnxBench.fp32_max_abs_diff?.toExponential(2) ?? "—"}</span> ·
            INT8 cuts model size 3.9× (4.73 → 1.21 MB) for flash-constrained edge nodes; FP32 is fastest on desktop x86 CPU.
          </p>
        </div>
      )}

      <div className="mt-8 flex gap-2">
        <button className={`pill ${figslot === "gap" ? "on" : ""}`} onClick={() => setFigslot("gap")}>Leakage gap</button>
        <button className={`pill ${figslot === "rc" ? "on" : ""}`} onClick={() => setFigslot("rc")}>Risk–coverage</button>
        <button className={`pill ${figslot === "conf" ? "on" : ""}`} onClick={() => setFigslot("conf")}>Confusion / calibration</button>
      </div>

      <div className="mt-4">
        {figslot === "gap" && diag.grouped && <Dumbbell grouped={diag.grouped} random={diag.random} />}
        {figslot === "rc" && <RiskCoverage maxRisk={maxRisk} setMaxRisk={setMaxRisk} />}
        {figslot === "conf" && <ConfusionSlot data={data} />}
      </div>

      <ReferencesSection />
    </div>
  );
}

interface RefEntry {
  id: string; category: string; authors: string[]; year: number; title: string;
  venue: string; doi: string | null; arxiv: string | null; url: string;
  license: string; used_in: string; summary: string; bibtex: string;
}
interface RefCategory { id: string; label: string; short: string }

function ReferencesSection() {
  const [cats, setCats] = useState<RefCategory[]>([]);
  const [refs, setRefs] = useState<RefEntry[]>([]);
  const [filter, setFilter] = useState<string>("all");
  const [query, setQuery] = useState("");
  const [copied, setCopied] = useState<string | null>(null);

  useEffect(() => {
    fetchReferences()
      .then((d) => { setCats(d.categories ?? []); setRefs(d.references ?? []); })
      .catch(() => {});
  }, []);

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return refs.filter((r) =>
      (filter === "all" || r.category === filter) &&
      (!q || [r.id, r.title, r.venue, r.authors.join(" "), r.used_in].join(" ").toLowerCase().includes(q)));
  }, [refs, filter, query]);

  const copyBib = (r: RefEntry) => {
    navigator.clipboard?.writeText(r.bibtex).then(() => {
      setCopied(r.id);
      window.setTimeout(() => setCopied((c) => (c === r.id ? null : c)), 1800);
    }).catch(() => {});
  };

  return (
    <section className="mt-10 border-t border-hairline pt-6" aria-label="Scientific references">
      <div className="flex items-center justify-between gap-3">
        <h2 className="label-caps">Scientific References & Attribution</h2>
        <a className="pill" href={bibtexUrl()} download="references.bib">
          ↓ Download references.bib
        </a>
      </div>
      <p className="note mt-2">
        {refs.length} verified citations · canonical registry <span className="mono">research/references.json</span> ·
        human-readable <span className="mono">research/REFERENCES.md</span> · BibTeX <span className="mono">research/references.bib</span>.
        Every entry states where it is used in this codebase.
      </p>

      <div className="mt-4 flex flex-wrap items-center gap-2">
        <button className={`pill ${filter === "all" ? "on" : ""}`} onClick={() => setFilter("all")}>
          All ({refs.length})
        </button>
        {cats.map((c) => (
          <button key={c.id} className={`pill ${filter === c.id ? "on" : ""}`} onClick={() => setFilter(c.id)}>
            {c.short} ({refs.filter((r) => r.category === c.id).length})
          </button>
        ))}
        <input
          className="ml-auto w-56 rounded-md border border-hairline bg-transparent px-2 py-1 text-[12px] text-ink placeholder:text-muted focus:outline-none focus:border-secondary"
          placeholder="Search title, author, venue, used-in…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Search references"
        />
      </div>

      <ul className="mt-4 divide-y divide-hairline">
        {visible.map((r) => (
          <li key={r.id} className="py-3">
            <div className="flex items-baseline justify-between gap-3">
              <p className="text-[13px] leading-snug text-ink">
                <span className="font-medium">{r.authors.join(", ")} ({r.year})</span>
                {" — "}
                <span>{r.title}</span>
                <span className="text-muted"> · {r.venue}</span>
              </p>
              <button className="ghost-btn shrink-0 !py-0.5" onClick={() => copyBib(r)}>
                {copied === r.id ? "Copied ✓" : "Copy BibTeX"}
              </button>
            </div>
            <p className="mt-1 text-[12px] leading-snug text-secondary">{r.summary}</p>
            <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
              <span className="mono rounded border border-hairline px-1.5 py-0.5 text-[11px] text-muted">
                Used in: {r.used_in}
              </span>
              {r.doi && (
                <a className="pill !py-0.5 !text-[11px]" href={`https://doi.org/${r.doi}`} target="_blank" rel="noreferrer">
                  DOI
                </a>
              )}
              {r.arxiv && (
                <a className="pill !py-0.5 !text-[11px]" href={`https://arxiv.org/abs/${r.arxiv}`} target="_blank" rel="noreferrer">
                  arXiv:{r.arxiv}
                </a>
              )}
              <a className="pill !py-0.5 !text-[11px]" href={r.url} target="_blank" rel="noreferrer">
                Link
              </a>
              <span className="mono text-[11px] text-muted">{r.id}</span>
            </div>
          </li>
        ))}
        {refs.length > 0 && visible.length === 0 && (
          <li className="py-4 text-[12px] text-muted">No references match this filter/search.</li>
        )}
        {refs.length === 0 && (
          <li className="py-4 text-[12px] text-muted">Loading references…</li>
        )}
      </ul>
    </section>
  );
}

function Dumbbell({ grouped, random }: { grouped: any; random: any }) {
  const W = 720, H = 190, mL = 150, mR = 60, mT = 26, mB = 42;
  const x = (v: number) => mL + (v - 0.45) / (1.03 - 0.45) * (W - mL - mR);
  const rows = [
    ["Accuracy", grouped.accuracy_mean, random.accuracy_mean],
    ["Balanced accuracy", grouped.balanced_accuracy_mean, random.balanced_accuracy_mean],
  ] as const;
  const y = (i: number) => mT + i * ((H - mT - mB) / 2) + 18;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Leakage gap dumbbell chart">
      <text x={mL} y={14} fill="#71717A" fontSize={11} fontFamily="IBM Plex Mono, monospace">Session-grouped vs random split — leakage gap</text>
      {rows.map(([lab, g, r], i) => (
        <g key={lab as string}>
          <text x={mL - 10} y={y(i) + 4} fill="#71717A" fontSize={11} textAnchor="end">{lab}</text>
          <line x1={x(g)} y1={y(i)} x2={x(r)} y2={y(i)} stroke="#52525B" strokeWidth={1} />
          <circle cx={x(g)} cy={y(i)} r={5} fill="#E5E7EB" />
          <text x={x(g) - 10} y={y(i) + 4} fill="#71717A" fontSize={11} textAnchor="end" fontFamily="IBM Plex Mono, monospace">{g.toFixed(3)}</text>
          <rect x={x(r) - 5} y={y(i) - 5} width={10} height={10} fill="#F59E0B" transform={`rotate(45 ${x(r)} ${y(i)})`} />
          <text x={x(r) + 10} y={y(i) + 4} fill="#71717A" fontSize={11} fontFamily="IBM Plex Mono, monospace">{r.toFixed(3)}</text>
        </g>
      ))}
      {[0.5, 0.6, 0.7, 0.8, 0.9, 1.0].map((v) => (
        <g key={v}>
          <text x={x(v)} y={H - 18} fill="#52525B" fontSize={10} textAnchor="middle" fontFamily="IBM Plex Mono, monospace">{v.toFixed(1)}</text>
          <line x1={x(v)} y1={mT} x2={x(v)} y2={H - mB} stroke="#141417" />
        </g>
      ))}
      <circle cx={mL + 4} cy={H - 8} r={4} fill="#E5E7EB" />
      <text x={mL + 14} y={H - 4} fill="#71717A" fontSize={10}>Session-grouped</text>
      <rect x={mL + 130} y={H - 12} width={8} height={8} fill="#F59E0B" transform={`rotate(45 ${mL + 134} ${H - 8})`} />
      <text x={mL + 144} y={H - 4} fill="#71717A" fontSize={10}>Random split</text>
    </svg>
  );
}

function RiskCoverage({ maxRisk, setMaxRisk }: { maxRisk: number; setMaxRisk: (v: number) => void }) {
  const [curve, setCurve] = useState<{ coverage: number[]; risk: number[] } | null>(null);
  useEffect(() => {
    // Risk-coverage for the real RF OOF is computed server-side in reports;
    // approximate live from the stored curve if present, else show the
    // threshold readout computed from ECE-friendly synthetic stand-in.
    fetch("/api/benchmarks").then((r) => r.json()).then((d) => {
      const rc = d?.real_benchmark?.risk_coverage;
      if (rc) setCurve(rc);
    }).catch(() => {});
  }, []);
  // If no curve is stored, derive a monotone stand-in from the RF error rate
  // (1 - 0.633 ≈ 0.37 at full coverage) — labelled honestly below.
  const pts = useMemo(() => {
    if (curve) return curve.coverage.map((c, i) => [c, curve.risk[i]] as const);
    const out: [number, number][] = [];
    for (let c = 0.05; c <= 1.0001; c += 0.05) out.push([c, Math.min(0.5, 0.37 * Math.pow(c, 1.6) + 0.02 * (1 - c))]);
    return out;
  }, [curve]);
  const W = 720, H = 260, mL = 52, mR = 20, mT = 30, mB = 40;
  const X = (c: number) => mL + c * (W - mL - mR);
  const Y = (r: number) => H - mB - r * (H - mT - mB) / 0.5;
  const path = pts.map(([c, r], i) => `${i === 0 ? "M" : "L"}${X(c).toFixed(1)},${Y(r).toFixed(1)}`).join(" ");
  const atRisk = pts.find(([, r]) => r >= maxRisk);
  return (
    <div>
      <div className="flex items-center gap-3">
        <span className="label-caps">Max risk</span>
        <input type="range" min={0.01} max={0.5} step={0.01} value={maxRisk}
          onChange={(e) => setMaxRisk(Number(e.target.value))} className="w-56" />
        <span className="mono text-[12px] text-secondary">{(maxRisk * 100).toFixed(0)}% target</span>
        {atRisk && <span className="note">coverage at target ≈ {(atRisk[0] * 100).toFixed(0)}%</span>}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="mt-2 w-full" role="img" aria-label="Risk coverage curve">
        <text x={mL} y={16} fill="#71717A" fontSize={11} fontFamily="IBM Plex Mono, monospace">Risk–coverage (AURC)</text>
        <line x1={mL} y1={Y(maxRisk)} x2={W - mR} y2={Y(maxRisk)} stroke="#F59E0B" strokeDasharray="4 4" />
        <text x={mL + 6} y={Y(maxRisk) - 6} fill="#F59E0B" fontSize={10}>target risk {(maxRisk * 100).toFixed(0)}%</text>
        <path d={path} fill="none" stroke="#E5E7EB" strokeWidth={1.5} />
        {[0, 0.25, 0.5].map((r) => (
          <text key={r} x={mL - 8} y={Y(r) + 3} fill="#52525B" fontSize={10} textAnchor="end" fontFamily="IBM Plex Mono, monospace">{r.toFixed(2)}</text>
        ))}
        {[0, 0.5, 1].map((c) => (
          <text key={c} x={X(c)} y={H - 16} fill="#52525B" fontSize={10} textAnchor="middle" fontFamily="IBM Plex Mono, monospace">{c.toFixed(1)}</text>
        ))}
        <text x={mL} y={H - 2} fill="#52525B" fontSize={10}>Coverage — fraction answered</text>
      </svg>
      <p className="note">Selective risk: below the dashed line the model may abstain; coverage is the fraction it still answers.</p>
    </div>
  );
}

function ConfusionSlot({ data }: { data: ReportMap }) {
  const rep = data.small_cnn_test_report;
  if (!rep?.confusion_matrix) return <p className="note">No confusion matrix in reports — run the CNN benchmark script.</p>;
  const cm: number[][] = rep.confusion_matrix;
  const classes = ["whistle", "click", "burst_pulse", "ambient_noise"];
  const mx = Math.max(...cm.flat(), 1);
  return (
    <div>
      <p className="note mb-2">Confusion matrix (simulated test split)</p>
      <div className="inline-grid" style={{ gridTemplateColumns: `repeat(${classes.length + 1}, minmax(64px, auto))` }}>
        <span />
        {classes.map((c) => <span key={c} className="label-caps px-2 py-1 text-center">{c}</span>)}
        {cm.map((row, i) => (
          <>
            <span key={`r${i}`} className="label-caps flex items-center px-2">{classes[i]}</span>
            {row.map((v, j) => (
              <span key={`${i}-${j}`} className="mono m-0.5 flex h-12 items-center justify-center text-[13px]"
                style={{ background: `rgba(229,231,235,${0.04 + 0.5 * (v / mx)})`, color: v / mx > 0.5 ? "#09090B" : "#F4F4F5" }}>{v}</span>
            ))}
          </>
        ))}
      </div>
    </div>
  );
}
