import { useState } from "react";
import ListenDetect from "./views/ListenDetect";
import TrainModel from "./views/TrainModel";
import Benchmarks from "./views/Benchmarks";
import PodIntelligence from "./components/PodIntelligence";
import DesignRationale from "./components/DesignRationale";
import SystemDrawer from "./components/SystemDrawer";
import { IS_STATIC_DEMO, type AudioMeta } from "./api";

type Tab = "listen" | "pod" | "train" | "benchmarks" | "architecture";
type Mode = "simple" | "research";

const CLI_SNIPPETS: [string, string][] = [
  ["Local Workbench (v2.0.0)", "python run.py --open"],
  ["Docker (Public Demo)", "docker run -e DELPHINUS_PUBLIC_DEMO=1 -p 8000:8000 delphinus:2.0.0"],
  ["ONNX Batch Scan", "python scripts/batch_scan.py audio_dir/ --runtime onnx --basin north_atlantic --out scans.jsonl"],
  ["Bulk Segment Slicer", "python scripts/extract_segments.py --detections scans.jsonl --audio-dir audio_dir/ --out clips/"],
];

export default function App() {
  const [tab, setTab] = useState<Tab>("listen");
  const [mode, setMode] = useState<Mode>("simple");   // Simple by default
  const [modelPreset, setModelPreset] = useState("starter");
  const [sysOpen, setSysOpen] = useState(false);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [activeAudio, setActiveAudio] = useState<AudioMeta | null>(null);
  const [jumpTarget, setJumpTarget] = useState<{ start: number; end: number; nonce: number } | null>(null);
  const research = mode === "research";

  const tabs: [Tab, string, string][] = [
    ["listen", research ? "Analyze" : "Listen & Detect", "Analyze"],
    ["pod", "Pod Intelligence", "Pod Intelligence"],
    ["train", research ? "Train" : "Train Model", "Train"],
    ["benchmarks", "Benchmarks", "Benchmarks"],
    ["architecture", "Architecture", "Architecture"],
  ];

  const copyCli = (idx: number, cmd: string) => {
    navigator.clipboard?.writeText(cmd).then(() => {
      setCopiedIdx(idx);
      window.setTimeout(() => setCopiedIdx((c) => (c === idx ? null : c)), 1500);
    }).catch(() => {});
  };

  return (
    <div className="min-h-screen overflow-x-clip bg-carbon text-ink">
      {/* 52px top bar (wraps cleanly on narrow mobile viewports) */}
      <header className="sticky top-0 z-10 border-b border-hairline bg-carbon/95 backdrop-blur">
        <div className="mx-auto flex min-h-[52px] max-w-workbench flex-wrap items-center justify-between gap-x-2 gap-y-1.5 px-3 py-1.5 sm:h-[52px] sm:flex-nowrap sm:gap-6 sm:px-8 sm:py-0">
          <span className="flex items-center gap-2">
            <svg width="18" height="18" viewBox="0 0 32 32" aria-hidden="true" className="shrink-0"><rect x="0.5" y="0.5" width="31" height="31" rx="7" fill="#09090B" stroke="#27272A"/><path d="M6 20C10 20 12 11 16.5 10.5C20 10.1 22 12.5 26 12" stroke="#F4F4F5" strokeWidth="2" strokeLinecap="round" fill="none"/><path d="M6 24C10 24 12.5 16.5 16.5 15.8C19.5 15.3 22 17 26 16.5" stroke="#F4F4F5" strokeOpacity="0.45" strokeWidth="1.4" strokeLinecap="round" fill="none"/></svg>
            <span className="font-mono text-[12px] tracking-[0.22em] sm:text-[13px] sm:tracking-[0.32em]">DELPHINUS</span>
          </span>
          <span className="note mono hidden lg:inline">v2.0.0</span>
          <div className="flex items-center gap-1.5 sm:order-3 sm:gap-2">
            <span className="pill hidden md:inline-flex" title="Benchmark dataset">OpenWhistle · 96 kHz native</span>
            <button className="ghost-btn hidden !py-1 sm:inline-flex" onClick={() => setSysOpen(!sysOpen)}>System</button>
            <div className="flex rounded-full border border-hairline p-0.5" role="group" aria-label="Mode">
              <button className={`pill !border-0 ${!research ? "on" : ""}`} onClick={() => { setMode("simple"); if (tab === "benchmarks") setTab("listen"); }}>
                Simple
              </button>
              <button className={`pill !border-0 ${research ? "on" : ""}`} onClick={() => setMode("research")}>
                Research
              </button>
            </div>
          </div>
          <nav className="flex w-full items-center justify-center gap-1 sm:order-2 sm:w-auto sm:flex-1" aria-label="Primary">
            {tabs.map(([id, simpleLabel, researchLabel]) => (
              <button key={id} onClick={() => setTab(id)}
                className={`px-2 py-1 text-[11px] tracking-wide sm:px-3 sm:py-1.5 sm:text-[12px] ${tab === id ? "text-ink" : "text-secondary hover:text-ink"}`}>
                <span className={tab === id ? "border-b border-signal pb-1" : ""}>
                  {research ? researchLabel : simpleLabel}
                </span>
              </button>
            ))}
          </nav>
        </div>
      </header>

      {sysOpen && <SystemDrawer />}

      {IS_STATIC_DEMO && (
        <section className="border-b border-hairline bg-surface/60" aria-label="DELPHINUS Live Demo">
          <div className="mx-auto max-w-workbench px-4 py-6 sm:px-8">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="max-w-2xl">
                <p className="mono text-[11px] uppercase tracking-[0.18em] text-secondary">
                  DELPHINUS v2.0.0 · Open Cetacean Communication &amp; Pod Intelligence
                </p>
                <h1 className="mt-1.5 text-[22px] font-light tracking-tight text-ink sm:text-[26px]">
                  Signature whistle discovery, turn-taking statistics, bioacoustic syntax &amp; Perch 2.0 transfer learning
                </h1>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <a className="primary-btn" href="#workbench" onClick={() => setTab("pod")}>Try Pod Demo ↓</a>
                <button className="ghost-btn" onClick={() => setTab("architecture")}>Why This Architecture</button>
                <button className="ghost-btn" onClick={() => setTab("benchmarks")}>Benchmarks &amp; Citations</button>
                <a className="ghost-btn" href="https://github.com/Alphalite07/Animal-Classifier" target="_blank" rel="noreferrer">GitHub ↗</a>
              </div>
            </div>
            <div className="mt-4 flex flex-wrap items-center gap-2">
              <span className="pill">SIGID Voices &amp; Turn-Taking</span>
              <span className="pill">Perch 2.0 ONNX 0.865 Bal. Acc.</span>
              <span className="pill">ONNX 1.56× CPU</span>
              <span className="pill">68 Verified Citations</span>
              <span className="pill">MIT</span>
            </div>
            <p className="note mt-3">
              Interactive Browser Demo (100% client-side) · Run <span className="mono text-secondary">python run.py</span> or Docker locally for 500 MB+ streaming, ONNX/Perch 2.0 inference, and batch CLI.
            </p>
          </div>
        </section>
      )}

      <main id="workbench" className="mx-auto max-w-workbench px-4 pb-16 pt-6 sm:px-8">
        <div className={tab === "listen" ? "" : "hidden"}>
          <ListenDetect
            research={research}
            modelPreset={modelPreset}
            externalAudio={activeAudio}
            onAudioChange={setActiveAudio}
            jumpTarget={jumpTarget}
          />
        </div>
        {tab === "pod" && (
          <PodIntelligence
            audio={activeAudio}
            research={research}
            onAdoptAudio={(m) => setActiveAudio(m)}
            onJumpToSpectrogram={(start, end) => {
              setJumpTarget((prev) => ({ start, end, nonce: (prev?.nonce ?? 0) + 1 }));
              setTab("listen");
            }}
          />
        )}
        {tab === "train" && (
          <TrainModel onActivate={() => { setModelPreset("starter"); setTab("listen"); }} />
        )}
        {tab === "benchmarks" && <Benchmarks />}
        {tab === "architecture" && <DesignRationale />}

        {IS_STATIC_DEMO && (
          <section className="mt-12 border-t border-hairline pt-6" aria-label="Quickstart and CLI">
            <div className="label-caps">Quickstart &amp; CLI (Local Full-Stack Engine)</div>
            <div className="mt-3 grid gap-3 md:grid-cols-2">
              {CLI_SNIPPETS.map(([title, cmd], i) => (
                <div key={title} className="flex items-center justify-between gap-2 rounded-md border border-hairline bg-surface px-3 py-2">
                  <div className="min-w-0">
                    <div className="text-[11px] text-secondary">{title}</div>
                    <code className="mono block truncate text-[11px] text-ink">{cmd}</code>
                  </div>
                  <button className="pill shrink-0" onClick={() => copyCli(i, cmd)}>
                    {copiedIdx === i ? "Copied ✓" : "Copy"}
                  </button>
                </div>
              ))}
            </div>
          </section>
        )}

        <footer className="hairline mt-16 pt-4">
          <p className="note">
            {research
              ? "Real OpenWhistle metrics are session-grouped CV — see research/. Social/behavioral cues are literature-grounded acoustic correlates, not literal translation."
              : "Tip: dolphin whistles sit above human hearing — press “Slow Down to Hear Dolphins” to hear them."}
          </p>
        </footer>
      </main>
    </div>
  );
}
