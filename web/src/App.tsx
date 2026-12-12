import { useState } from "react";
import ListenDetect from "./views/ListenDetect";
import TrainModel from "./views/TrainModel";
import Benchmarks from "./views/Benchmarks";
import SystemDrawer from "./components/SystemDrawer";

type Tab = "listen" | "train" | "benchmarks";
type Mode = "simple" | "research";

export default function App() {
  const [tab, setTab] = useState<Tab>("listen");
  const [mode, setMode] = useState<Mode>("simple");   // Simple by default
  const [modelPreset, setModelPreset] = useState("starter");
  const [sysOpen, setSysOpen] = useState(false);
  const research = mode === "research";

  const tabs: [Tab, string, string][] = [
    ["listen", research ? "Listen" : "Listen & Detect", research ? "Analyze" : "Listen & Detect"],
    ["train", research ? "Train" : "Train Model", research ? "Train" : "Train Model"],
    ["benchmarks", "Benchmarks", "Benchmarks"],
  ];

  return (
    <div className="min-h-screen bg-carbon text-ink">
      {/* 52px top bar */}
      <header className="sticky top-0 z-10 border-b border-hairline bg-carbon/95 backdrop-blur">
        <div className="mx-auto flex h-[52px] max-w-workbench items-center gap-6 px-8">
          <span className="font-mono text-[13px] tracking-[0.32em]">DELPHINUS</span>
          <span className="note mono hidden lg:inline">v1.0.0</span>
          <nav className="flex flex-1 items-center justify-center gap-1" aria-label="Primary">
            {tabs.map(([id, simpleLabel, researchLabel]) => (
              <button key={id} onClick={() => setTab(id)}
                className={`px-3 py-1.5 text-[12px] tracking-wide ${tab === id ? "text-ink" : "text-secondary hover:text-ink"}`}>
                <span className={tab === id ? "border-b border-signal pb-1" : ""}>
                  {research ? researchLabel : simpleLabel}
                </span>
              </button>
            ))}
          </nav>
          <div className="flex items-center gap-2">
            <span className="pill hidden md:inline-flex" title="Benchmark dataset">OpenWhistle · 96 kHz native</span>
            <button className="ghost-btn !py-1" onClick={() => setSysOpen(!sysOpen)}>System</button>
            <div className="flex rounded-full border border-hairline p-0.5" role="group" aria-label="Mode">
              <button className={`pill !border-0 ${!research ? "on" : ""}`} onClick={() => { setMode("simple"); if (tab === "benchmarks") setTab("listen"); }}>
                Simple
              </button>
              <button className={`pill !border-0 ${research ? "on" : ""}`} onClick={() => setMode("research")}>
                Research
              </button>
            </div>
          </div>
        </div>
      </header>

      {sysOpen && <SystemDrawer />}

      <main className="mx-auto max-w-workbench px-8 pb-16 pt-6">
        {tab === "listen" && <ListenDetect research={research} modelPreset={modelPreset} />}
        {tab === "train" && (
          <TrainModel onActivate={() => { setModelPreset("starter"); setTab("listen"); }} />
        )}
        {tab === "benchmarks" && <Benchmarks />}
        <footer className="hairline mt-16 pt-4">
          <p className="note">
            {research
              ? "Real OpenWhistle metrics are session-grouped CV — see research/. Simulated presets are labelled as such."
              : "Tip: dolphin whistles sit above human hearing — press “Slow Down to Hear Dolphins” to hear them."}
          </p>
        </footer>
      </main>
    </div>
  );
}
