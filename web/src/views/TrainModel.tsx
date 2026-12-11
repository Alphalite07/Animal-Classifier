import { useState } from "react";
import { trainSimple } from "../api";

// Guided 3-step builder. Step 1 data (built-in samples or a labelled folder
// path on this machine), step 2 speed/style, step 3 train + activate.
interface Props { onActivate: () => void; }

export default function TrainModel({ onActivate }: Props) {
  const [step, setStep] = useState(1);
  const [style, setStyle] = useState<"starter" | "standard">("starter");
  const [dataDir, setDataDir] = useState("");
  const [pct, setPct] = useState(0);
  const [phase, setPhase] = useState("");
  const [result, setResult] = useState<{ accuracy: number; classes: string[]; n_train: number } | null>(null);
  const [error, setError] = useState("");

  const run = async () => {
    setStep(3); setPct(0); setResult(null); setError("");
    try {
      const res = await trainSimple(style === "starter" ? dataDir : "", (p, s) => {
        setPct(p); setPhase(s);
      });
      setResult(res); setPct(100);
    } catch (e) { setError(String(e)); }
  };

  const correct = result ? Math.round((result.accuracy ?? 0) * result.n_train / 4) : 0;

  return (
    <div className="mx-auto max-w-[720px]">
      <ol className="flex gap-2">
        {[["1", "Pick your sounds"], ["2", "Pick speed"], ["3", "Train & test"]].map(([n, t]) => (
          <li key={n} className={`pill ${step === Number(n) ? "on" : ""} cursor-default`}>{n} · {t}</li>
        ))}
      </ol>

      {step === 1 && (
        <section className="mt-8">
          <h2 className="text-[15px] font-medium">Step 1 — Pick your sounds</h2>
          <p className="mt-2 max-w-[560px] text-[13px] leading-relaxed text-secondary">
            Use the built-in sample sounds to learn instantly, or point at a folder on this
            computer with one subfolder per sound kind (whistle/, click/, ocean_noise/),
            each holding .wav files.
          </p>
          <div className="mt-4 flex flex-wrap items-center gap-2">
            <button className="pill on" onClick={() => setDataDir("")}>Built-in samples</button>
            <input type="text" className="min-w-[300px] flex-1" placeholder="Or folder path, e.g. D:\\my_wavs"
              value={dataDir} onChange={(e) => setDataDir(e.target.value)} />
          </div>
          <button className="primary-btn mt-6" onClick={() => setStep(2)}>Continue</button>
        </section>
      )}

      {step === 2 && (
        <section className="mt-8">
          <h2 className="text-[15px] font-medium">Step 2 — Pick speed</h2>
          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <button onClick={() => setStyle("starter")}
              className={`rounded-lg border p-4 text-left ${style === "starter" ? "border-signal bg-surface" : "border-hairline"}`}>
              <div className="text-[13px] font-medium">Starter (Fast · ~5 sec)</div>
              <p className="note mt-1">Sound measurements + smart voting. Best to start with.</p>
            </button>
            <button onClick={() => setStyle("standard")}
              className={`rounded-lg border p-4 text-left ${style === "standard" ? "border-signal bg-surface" : "border-hairline"}`}>
              <div className="text-[13px] font-medium">Standard CNN (slower)</div>
              <p className="note mt-1">Deep learning on spectrogram pictures. Best measured accuracy on real OpenWhistle audio (0.650).</p>
            </button>
          </div>
          <div className="mt-6 flex gap-2">
            <button className="ghost-btn" onClick={() => setStep(1)}>Back</button>
            <button className="primary-btn" onClick={run}>Train my model</button>
          </div>
        </section>
      )}

      {step === 3 && (
        <section className="mt-8">
          <h2 className="text-[15px] font-medium">Step 3 — Train &amp; test</h2>
          {!result && !error && (
            <>
              <div className="mt-4 h-[3px] w-full bg-hairline">
                <div className="h-full bg-signal transition-all" style={{ width: `${pct}%` }} />
              </div>
              <p className="note mt-2">{phase || "training"} · {pct}%</p>
            </>
          )}
          {error && <p className="mt-4 text-[13px] text-amber">{error}</p>}
          {result && (
            <>
              <div className="mt-4 text-[20px] font-light">
                Your model correctly recognized {correct} out of {result.n_train} test sounds
                <span className="mono text-secondary"> ({Math.round((result.accuracy ?? 0) * 100)}%)</span>
              </div>
              <p className="note mt-1">
                Classes: {result.classes.join(", ")} · {style === "starter" ? "Starter" : "Standard CNN"}
              </p>
              <button className="primary-btn mt-6" onClick={onActivate}>Use My New Model</button>
            </>
          )}
        </section>
      )}
    </div>
  );
}
