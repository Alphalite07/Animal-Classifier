import { useEffect, useState } from "react";
import { bibtexUrl, fetchBasins, fetchSystemHealth, type BasinSummary } from "../api";

export default function SystemDrawer() {
  const [sys, setSys] = useState<Record<string, any> | null>(null);
  const [basins, setBasins] = useState<BasinSummary[]>([]);

  useEffect(() => {
    fetchSystemHealth().then(setSys).catch(() => setSys(null));
    fetchBasins().then(setBasins).catch(() => setBasins([]));
  }, []);

  const runtime = sys?.runtime ?? "onnx-cpu / sklearn";
  const refCount = sys?.references_count ?? 53;

  return (
    <div className="border-b border-hairline bg-surface">
      <div className="mx-auto flex max-w-workbench items-center justify-between px-8 pt-4">
        <span className="mono text-[11px] text-secondary">DELPHINUS v1.2.0</span>
        <span className="mono text-[11px] text-secondary">
          Active runtime: <span className="text-ink">{runtime}</span> · {basins.length || 7} ocean basins
        </span>
      </div>
      <div className="mx-auto grid max-w-workbench gap-6 px-8 py-5 md:grid-cols-4">
        <div>
          <div className="label-caps">Sampling &amp; Ocean Basins</div>
          <p className="mono mt-1 text-[12px] leading-relaxed text-secondary">
            analysis 22,050 Hz · Perch 2.0 32 kHz (5 s)<br />
            OpenWhistle native 96 kHz · clicks peak 20–150 kHz<br />
            {basins.length > 0
              ? `Basins: ${basins.map((b) => b.id).join(", ")}`
              : "7 ocean basins · 13 cetacean species (IUCN/OBIS/NOAA)"}
          </p>
        </div>
        <div>
          <div className="label-caps">Models &amp; Runtime</div>
          <p className="mono mt-1 text-[12px] leading-relaxed text-secondary">
            Starter · Random Forest (beginner_model.py)<br />
            Standard · SmallCNN ONNX / PyTorch (0.650 bal-acc)<br />
            Perch 2.0 ONNX · 1536-dim probe (0.865 bal-acc)<br />
            Whale Adapter · google/multispecies-whale (optional)
          </p>
        </div>
        <div>
          <div className="label-caps">Reproduce</div>
          <pre className="mono mt-1 overflow-x-auto text-[11px] leading-relaxed text-secondary">{`python scripts/export_onnx.py --quantize int8
python scripts/benchmark_perch.py
python scripts/extract_segments.py --help
python -m pytest -q`}</pre>
        </div>
        <div>
          <div className="label-caps">Citation</div>
          <pre className="mono mt-1 overflow-x-auto text-[11px] leading-relaxed text-secondary">{`@misc{dolphin_acoustic_intelligence,
  title={Dolphin Acoustic Intelligence}, year={2026},
  howpublished={github.com/Alphalite07/Animal-Classifier}}`}</pre>
          <div className="label-caps mt-3">References</div>
          <p className="mono mt-1 text-[12px] leading-relaxed text-secondary">
            <a className="underline decoration-hairline underline-offset-2 hover:text-ink" href="#benchmarks">Benchmarks → Scientific References &amp; Attribution</a>
            <br />{refCount} verified citations · <a className="underline decoration-hairline underline-offset-2 hover:text-ink" href={bibtexUrl()}>references.bib</a>
          </p>
        </div>
      </div>
    </div>
  );
}
