# Dolphin Acoustic Intelligence

[![CI](https://github.com/Alphalite07/Animal-Classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphalite07/Animal-Classifier/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-20%20passing-brightgreen)

Research platform for dolphin call-type classification, acoustic similarity
search, and **leakage-proof evaluation** (session-grouped CV), grounded in
peer-reviewed bioacoustics literature ([research/](research/)). Benchmarks
run on both **real OpenWhistle hydrophone audio** (CC BY 4.0) and a clearly
labelled **simulated** suite used only for controlled ablation.

![Analyze workbench](docs/screenshots/analyze_1440.png)
![Benchmarks](docs/screenshots/benchmarks_real_1440.png)
![Library](docs/screenshots/library_1440.png)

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
python scripts/fetch_openwhistle.py        # real OpenWhistle subset (CC BY 4.0)
python scripts/real_benchmark.py           # RF + leakage diagnostic (real)
python scripts/real_cnn_ablation.py        # SmallCNN ablations (real)
python scripts/foundation_benchmark.py     # foundation probe (real)
python -m pytest -q                        # 20 tests
streamlit run frontend/app.py              # workbench UI :8501 (opens in Analyze)
uvicorn api.main:app --port 8000           # API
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
