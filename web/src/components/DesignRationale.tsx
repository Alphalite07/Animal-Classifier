/**
 * DELPHINUS v2.0.0 — "Why We Chose Each Method & Architecture"
 * Evidence-backed editorial design rationale citing real measured JSON reports
 * and peer-reviewed literature, plus a monochrome SVG System Architecture diagram.
 */

const DECISIONS: { num: string; title: string; metric: string; body: string; cite: string }[] = [
  {
    num: "01",
    title: "Why Perch 2.0 ONNX (0.865) Beat Wav2Vec2 (0.535) by +33 pp",
    metric: "0.865 vs 0.535 · p = 6.84×10⁻¹⁹",
    body: "Speech SSL backbones like Wav2Vec2 resample to 16 kHz (8 kHz Nyquist), truncating upper bottlenose whistle contours (5–20 kHz) and encoding human speech priors. Google Perch 2.0 operates natively at 32 kHz (16 kHz Nyquist) with cross-taxa bioacoustic pretraining, achieving 0.865 balanced accuracy, 0.093 ECE, and −0.21 pp leakage gap on OpenWhistle 5-fold grouped CV at 22.2 ms/clip on CPU.",
    cite: "van Merriënboer et al. (2025) arXiv:2508.04665 · reports/perch_benchmark.json",
  },
  {
    num: "02",
    title: "Why FastAPI Streaming + React Canvas Replaced Streamlit",
    metric: "< 250 MB RAM on 500 MB–2 GB WAV/FLAC",
    body: "Field hydrophone deployments routinely produce 500 MB–2 GB recordings. Streamlit reruns scripts and copies buffers in RAM, trapping users in 4-second slices. DELPHINUS streams uploads in 4 MB disk chunks, scans 10 s blocks over SSE, builds a peak-preserving max-pooled overview spectrogram pyramid (<= 1,400 columns), and serves seamless 30 s lookahead audio chunks from any timestamp.",
    cite: "api/main.py · web/src/components/SpectrogramCanvas.tsx",
  },
  {
    num: "03",
    title: "Why ONNX FP32 (1.56×) + Honest INT8 Edge Finding",
    metric: "1.56× B1 / 1.44× B16 · parity 3.81e-06",
    body: "Exporting SmallCNN to ONNX (opset 17, dynamic batch/time axes) removes the entire PyTorch dependency at inference time while speeding up CPU latency 1.56× (batch 1: 2.78 → 1.78 ms/win) and 1.44× (batch 16: 0.71 → 0.49 ms/win). Dynamic INT8 shrinks model size 3.9× (4.73 → 1.21 MB) for flash-constrained edge storage, but runs slower on non-VNNI desktop x86 CPUs (9.77 ms/win) — reported honestly rather than hidden.",
    cite: "scripts/export_onnx.py · models/onnx_runtime.py · reports/onnx_benchmark.json",
  },
  {
    num: "04",
    title: "Why Session-Grouped CV & Leakage Diagnostics Are Mandatory",
    metric: "Leakage gap +2.99 pp (RF) · −0.21 pp (Perch 2.0)",
    body: "Splitting clips randomly leaks hydrophone noise floors, propagation channels, and individual animals across train and test sets—inflating marine mammal accuracy by up to +28–41 pp (Frey 2026). Every DELPHINUS benchmark enforces StratifiedGroupKFold by recording session_id with an explicit zero-overlap audit_sessions() assertion.",
    cite: "Frey (2026) doi:10.32942/x2p68x · evaluation/leakage.py",
  },
  {
    num: "05",
    title: "Why Time-Roll Helped Real Audio (0.613 → 0.650) & PCEN Stayed Optional",
    metric: "+3.7 pp real audio (reversed synthetic failure)",
    body: "Circular time-roll augmentation hurt on our synthetic miniature (E4) but improved real OpenWhistle grouped CV from 0.613 to 0.650 (E12), proving synthetic ablations do not transfer blindly to ocean hydrophones. PCEN proved neutral on OpenWhistle (0.615 vs 0.613) and remains an explicit toggle in Research Mode rather than an unverified default.",
    cite: "Murphy et al. (2022) · Olcay et al. (2025) · research/EXPERIMENTS.md",
  },
  {
    num: "06",
    title: "Why Evidence-Backed Pod Intelligence & Passports — Not Fake Translation",
    metric: "SIGID · 1,000× Permutation · MI Decay · < 25 KB Passports",
    body: "No validated dictionary maps dolphin vocalizations to English sentences. Instead of speculative LLM translations, DELPHINUS v2.0.0 delivers falsifiable bioacoustics: Sakoe–Chiba DTW SIGID clustering, exact Phipson–Smyth turn-taking permutation p-values, Zipf brevity & Sainburg MI decay, Benjamini–Hochberg ethogram grounding, pure-contour FM resynthesis, and zero-audio Pod Passports (< 25 KB) for cross-deployment re-identification.",
    cite: "Janik et al. (2013) · King & Janik (2013) · Kershenbaum et al. (2016) · Sainburg et al. (2019)",
  },
];

export default function DesignRationale() {
  return (
    <section aria-label="Architecture and Design Rationale">
      <div className="label-caps">DELPHINUS v2.0.0 · Engineering &amp; Scientific Design Rationale</div>
      <h2 className="mt-1 text-[22px] font-light text-ink">
        Why we chose each method, model &amp; architecture
      </h2>
      <p className="note mt-1 max-w-3xl">
        Every architectural choice in DELPHINUS is backed by measured benchmarks in{" "}
        <span className="mono text-secondary">reports/</span> and peer-reviewed bioacoustics literature — including negative and neutral results.
      </p>

      {/* Monochrome SVG System Architecture Diagram */}
      <div className="mt-6 overflow-x-auto rounded-lg border border-hairline bg-surface/50 p-4">
        <div className="label-caps mb-2">End-to-End Streaming &amp; Pod Intelligence Architecture</div>
        <svg viewBox="0 0 960 156" className="min-w-[680px] w-full" role="img" aria-label="DELPHINUS v2.0.0 system architecture flow diagram">
          <defs>
            <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#71717A" />
            </marker>
          </defs>
          {[
            { x: 10, w: 145, t1: "1. Audio Ingest", t2: "500 MB+ WAV/FLAC", t3: "Open-Ocean S3" },
            { x: 170, w: 145, t1: "2. Streaming DSP", t2: "DC-Free Health", t3: "Mel Pyramid & F0" },
            { x: 330, w: 145, t1: "3. Edge Inference", t2: "Perch 2.0 (0.865)", t3: "ONNX FP32 (1.56×)" },
            { x: 490, w: 145, t1: "4. Pod Discovery", t2: "5-Class Repertoire", t3: "SIGID DTW Voices" },
            { x: 650, w: 145, t1: "5. Comm. & Laws", t2: "1000× Perm. Test", t3: "MI Decay & Ethogram" },
            { x: 810, w: 140, t1: "6. Open Exports", t2: "Raven v2 / GraphML", t3: "Pod Passports" },
          ].map((b, i) => (
            <g key={b.t1}>
              <rect x={b.x} y={24} width={b.w} height={106} rx={6} fill="#09090B" stroke={i === 2 || i === 4 ? "#F59E0B" : "#27272A"} strokeWidth={1.2} />
              <text x={b.x + 10} y={50} fill="#F4F4F5" fontSize={11} fontFamily="IBM Plex Mono, monospace" fontWeight="600">{b.t1}</text>
              <text x={b.x + 10} y={76} fill="#A1A1AA" fontSize={10.5} fontFamily="Inter, sans-serif">{b.t2}</text>
              <text x={b.x + 10} y={98} fill="#71717A" fontSize={10} fontFamily="IBM Plex Mono, monospace">{b.t3}</text>
              {i < 5 && (
                <line x1={b.x + b.w + 2} y1={77} x2={b.x + b.w + 13} y2={77} stroke="#71717A" strokeWidth={1.3} markerEnd="url(#arr)" />
              )}
            </g>
          ))}
        </svg>
      </div>

      {/* 6 Evidence-Backed Decision Cards */}
      <div className="mt-6 grid gap-4 md:grid-cols-2">
        {DECISIONS.map((d) => (
          <article key={d.num} className="rounded-lg border border-hairline bg-surface/40 p-4">
            <div className="flex items-baseline justify-between gap-2">
              <span className="mono text-[11px] text-amber">{d.num}</span>
              <span className="mono text-[11px] text-secondary">{d.metric}</span>
            </div>
            <h3 className="mt-1 text-[14px] font-medium text-ink">{d.title}</h3>
            <p className="mt-2 text-[12px] leading-relaxed text-secondary">{d.body}</p>
            <p className="mono mt-2.5 text-[10.5px] text-muted">{d.cite}</p>
          </article>
        ))}
      </div>
    </section>
  );
}
