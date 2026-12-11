# Dolphin Acoustic Intelligence

[![CI](https://github.com/Alphalite07/Animal-Classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphalite07/Animal-Classifier/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-24%20passing-brightgreen)

Research platform for dolphin call-type classification, acoustic similarity
search, and **leakage-proof evaluation** (session-grouped CV), grounded in
peer-reviewed bioacoustics literature ([research/](research/)). Benchmarks
run on both **real OpenWhistle hydrophone audio** (CC BY 4.0) and a clearly
labelled **simulated** suite used only for controlled ablation.

![Simple mode — whistle detected](docs/screenshots/simple_scanned_1440.png)
![Research mode with DSP strip](docs/screenshots/research_dsp_1440.png)
![Benchmarks — real OpenWhistle](docs/screenshots/benchmarks_1440.png)

## Pipeline

```
WAV (native SR logged) -> resample -> band-pass -> RMS norm -> 2 s segment
  -> log-mel / PCEN spectrogram -> SmallCNN | CNN-Transformer | foundation probe
  -> calibration (temperature scaling) -> selective abstention (risk-coverage)
Evaluation: StratifiedGroupKFold by recording session + leakage diagnostic
            (grouped vs random split gap, Frey 2026 doi:10.32942/x2p68x)
```

## Benchmarks (auto-generated: research/RESULTS_TABLE.md)

**Real audio** — OpenWhistle review-sample, 480 clips, 189 sessions, 96 kHz
native, whistle vs noise, session-grouped 5-fold CV:

| Model | Balanced acc. | Macro F1 | ECE |
|---|---|---|---|
| RandomForest | 0.633 | 0.633 | 0.030 |
| Leakage gap (random − grouped) | **+2.99 pp** | — | — |
| Foundation probe (OpenWhistle-Wav2Vec2.0-10pct, 94.4M) | 0.535 | 0.535 | 0.315 |
| SmallCNN log-mel | 0.613 | 0.612 | 0.107 |
| SmallCNN + time-roll | **0.650** | 0.635 | 0.050 |
| SmallCNN PCEN | 0.615 | 0.609 | 0.074 |

McNemar foundation-vs-RF: p = 0.0022 (RF significantly better on this subset).
Time-roll **helps on real audio**, reversing its synthetic failure — see
[research/EXPERIMENTS.md](research/EXPERIMENTS.md). **Simulated** results are
reported separately in RESULTS_TABLE.md and validate the pipeline only.

## Quickstart

```bash
pip install -r requirements.txt
cd web && npm ci && npm run build && cd ..   # React UI -> web/dist
python run.py                                # app at http://localhost:8000 (Simple mode by default)
python -m pytest -q                          # 24 tests
```

New to this? **[GETTING_STARTED.md](GETTING_STARTED.md)** explains the model in
3 steps (see also the in-app **Train Model** wizard). The `Research` toggle in
the top bar reveals the full DSP strip, exact telemetry, Grad-CAM, and Raven
Pro export — every metric from `research/` is unchanged.

Benchmark scripts (real OpenWhistle, CC BY 4.0):

```bash
python scripts/fetch_openwhistle.py
python scripts/real_benchmark.py
python scripts/real_cnn_ablation.py
python scripts/foundation_benchmark.py
```

## Citation

```bibtex
@misc{dolphin_acoustic_intelligence,
  title  = {Dolphin Acoustic Intelligence: leakage-proof classification
            and similarity search for dolphin vocalisations},
  year   = {2026},
  howpublished = {\url{https://github.com/Alphalite07/Animal-Classifier}},
  note   = {See research/REFERENCES.md for underlying literature}
}
```

See [MODEL_CARD.md](MODEL_CARD.md), [DATASET_CARD.md](DATASET_CARD.md),
[REPRODUCIBILITY.md](REPRODUCIBILITY.md), and [CITATION.cff](CITATION.cff).
Real-data credit: OpenWhistle / dolphinteam (CC BY 4.0); Watkins Marine
Mammal Sound Database, Woods Hole Oceanographic Institution (Sayigh et al.
2016, doi:10.1121/2.0000358).
