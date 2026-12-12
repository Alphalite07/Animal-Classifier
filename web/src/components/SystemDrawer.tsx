export default function SystemDrawer() {
  return (
    <div className="border-b border-hairline bg-surface">
      <div className="mx-auto max-w-workbench px-8 pt-4">
        <span className="mono text-[11px] text-secondary">DELPHINUS v1.1.0</span>
      </div>
      <div className="mx-auto grid max-w-workbench gap-6 px-8 py-5 md:grid-cols-4">
        <div>
          <div className="label-caps">Sampling</div>
          <p className="mono mt-1 text-[12px] leading-relaxed text-secondary">
            analysis 22,050 Hz · Nyquist 11,025 Hz<br />
            OpenWhistle native 96 kHz · clicks peak 20–150 kHz (above analysis Nyquist)
          </p>
        </div>
        <div>
          <div className="label-caps">Models</div>
          <p className="mono mt-1 text-[12px] leading-relaxed text-secondary">
            Starter · Random Forest (beginner_model.py)<br />
            Standard · SmallCNN + Time-Roll (checkpoints/small_cnn.pt)<br />
            Research · OpenWhistle-Wav2Vec2 probe
          </p>
        </div>
        <div>
          <div className="label-caps">Reproduce</div>
          <pre className="mono mt-1 overflow-x-auto text-[11px] leading-relaxed text-secondary">{`python scripts/fetch_openwhistle.py
python scripts/real_benchmark.py
python scripts/foundation_benchmark.py
python -m pytest -q`}</pre>
        </div>
        <div>
          <div className="label-caps">Citation</div>
          <pre className="mono mt-1 overflow-x-auto text-[11px] leading-relaxed text-secondary">{`@misc{dolphin_acoustic_intelligence,
  title={Dolphin Acoustic Intelligence}, year={2026},
  howpublished={github.com/Alphalite07/Animal-Classifier}}`}</pre>
          <div className="label-caps mt-3">References</div>
          <p className="mono mt-1 text-[12px] leading-relaxed text-secondary">
            <a className="underline decoration-hairline underline-offset-2 hover:text-ink" href="#benchmarks">Benchmarks → Scientific References & Attribution</a>
            <br />49 verified citations · <a className="underline decoration-hairline underline-offset-2 hover:text-ink" href="/api/references/bibtex">references.bib</a>
          </p>
        </div>
      </div>
    </div>
  );
}
