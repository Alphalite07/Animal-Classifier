# Dolphin Acoustic Intelligence

[![CI](https://github.com/Alphalite07/Animal-Classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphalite07/Animal-Classifier/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0EA5E9)](https://alphalite07.github.io/Animal-Classifier/)
![Version](https://img.shields.io/badge/version-1.2.0-blue)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-65%20passing-brightgreen)

Research platform for dolphin call-type classification, acoustic similarity
search, and **leakage-proof evaluation** (session-grouped CV), grounded in
peer-reviewed bioacoustics literature ([research/](research/)). Benchmarks
run on both **real OpenWhistle hydrophone audio** (CC BY 4.0) and a clearly
labelled **simulated** suite used only for controlled ablation.

![Interactive Browser Demo — 100% client-side Web Audio spectrogram, whistle contours, ocean-basin selector, and synced benchmarks](docs/screenshots/live_demo_1440.png)

*Interactive Live Demo ([alphalite07.github.io/Animal-Classifier](https://alphalite07.github.io/Animal-Classifier/)) — 100% client-side Web Audio FFT spectrograms, whistle contour tracking, `0.25×` time-expansion playback, and live synced Perch 2.0 / ONNX benchmarks.*

![Simple mode — whistle detected: full spectrogram with the swept whistle, audio-health badge, and the plain-English verdict](docs/screenshots/simple_scanned_1440.png)

*Simple mode — whistle detected, with full spectrogram, waveform minimap, audio-health badge and plain-English verdict.*

![Research mode — DSP strip with the cyan whistle-contour overlay and full telemetry](docs/screenshots/research_dsp_1440.png)

*Research mode — DSP strip, whistle-contour overlay, telemetry, and human-in-the-loop Verify/Reject controls.*

![Benchmarks — real OpenWhistle results table with the Nyquist ablation](docs/screenshots/benchmarks_1440.png)

*Benchmarks — real OpenWhistle grouped-CV table plus the Nyquist capture-rate ablation (96/48/24/22.05 kHz).*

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
| **Perch 2.0 ONNX probe (1536-dim, 32 kHz)** | **0.865** | **0.865** | **0.093** |
| SmallCNN + time-roll | 0.650 | 0.635 | 0.050 |
| RandomForest | 0.633 | 0.633 | 0.030 |
| Leakage gap (random − grouped, RF) | **+2.99 pp** | — | — |
| Leakage gap (random − grouped, Perch 2.0) | **−0.21 pp** | — | — |
| SmallCNN PCEN | 0.615 | 0.609 | 0.074 |
| SmallCNN log-mel | 0.613 | 0.612 | 0.107 |
| Foundation probe (OpenWhistle-Wav2Vec2.0-10pct, 94.4M) | 0.535 | 0.535 | 0.315 |

McNemar Perch 2.0 vs RF: **p = 6.84×10⁻¹⁹** (Perch 2.0 significantly better, 139 vs 28 discordant clips, 22.2 ms/clip CPU). McNemar Wav2Vec2 vs RF: p = 0.0022 (RF significantly better on this subset).
Time-roll **helps on real audio**, reversing its synthetic failure — see
[research/EXPERIMENTS.md](research/EXPERIMENTS.md). **Simulated** results are
reported separately in RESULTS_TABLE.md and validate the pipeline only.

### ONNX Edge Runtime CPU Benchmark (`reports/onnx_benchmark.json`)

`SmallCNN` exports to ONNX (`opset=17`, FP32 parity `max_abs_diff = 3.81e-06`) and runs with **zero PyTorch dependency** via `models/onnx_runtime.py`:

| Runtime | Model size | Batch 1 | Batch 16 | Speedup (B1 / B16) |
|---|---:|---:|---:|---:|
| PyTorch FP32 (CPU) | 4.74 MB | 2.78 ms/win | 0.71 ms/win | 1.00× / 1.00× |
| **ONNX FP32 (CPU · zero-PyTorch)** | 4.73 MB | **1.78 ms/win** | **0.49 ms/win** | **1.56× / 1.44×** |
| ONNX INT8 dynamic (CPU) | **1.21 MB** | 9.77 ms/win | 1.39 ms/win | 0.28× / 0.51× |

## Quickstart

```bash
pip install -r requirements.txt
cd web && npm ci && npm run build && cd ..   # React UI -> web/dist
python run.py                                # app at http://localhost:8000 (Simple mode by default)
python run.py --open                         # optional: also open your browser
python -m pytest -q                          # 65 tests
```

**Docker** (v1.2.0): `docker build -t delphinus:1.2.0 .` then
`docker run -p 8000:8000 delphinus:1.2.0`.

New to this? **[GETTING_STARTED.md](GETTING_STARTED.md)** explains the model in
3 steps (see also the in-app **Train Model** wizard). The `Research` toggle in
the top bar reveals the full DSP strip, exact telemetry, Grad-CAM, and Raven
Pro export — every metric from `research/` is unchanged.

### Full-timeline workbench (v1.2.0)

Recordings open on the **whole timeline** (Fit All), never trapped in a
4-second window — 500 MB+ files stream from disk without loading into memory.
A peak-preserving overview spectrogram keeps brief whistles visible at any
zoom-out; zoom presets (Fit All / 5m / 1m / 15s / 4s), a minimap brush,
wheel-zoom at the cursor, drag-box zoom, and double-click reset navigate the
full span. Playback streams continuously from any timestamp (1.0× / 0.5× /
0.25×, with optional server-side bandpass) with synced minimap +
spectrogram playheads. Keyboard: **Space** play/pause · **←/→** pan ·
**+/−** zoom · **0** fit all · **[/]** prev/next dolphin call · **?**
shortcuts popover. Uploads show byte-level progress with Cancel; scans can
be cancelled mid-run.

**v1.2.0 additions (BirdNET-Analyzer parity for marine bioacoustics):**
- **Bulk Segment Slicer** (`scripts/extract_segments.py` + `GET /api/audio/{id}/segments.zip`): low-RAM streaming clip extraction from `.jsonl`, `.csv`, or Raven Pro `.txt` tables into confidence-prefixed `.wav` folders + `segments_manifest.csv`, plus one-click **`Export Segments (.zip)`** in the web workbench.
- **ONNX Edge Runtime** (`scripts/export_onnx.py` + `models/onnx_runtime.py`): zero-PyTorch CPU inference (`--runtime auto|onnx|torch` in `batch_scan.py`, active runtime in `/api/health`) delivering **1.56× (B1) / 1.44× (B16)** FP32 speedup and **3.9× smaller** INT8 edge checkpoints.
- **Perch 2.0 ONNX + Multi-Species Cetacean Backbones** (`models/perch_onnx.py`, `models/multispecies.py`, `scripts/benchmark_perch.py`): 1536-dim bioacoustic embeddings reaching **0.865** grouped balanced accuracy on OpenWhistle (`−0.21 pp` leakage gap), plus optional `google/multispecies-whale` adapter.
- **Ocean-Basin & Seasonal Prior Filter** (`evaluation/ocean_filter.py`, `data/cetacean_basins.json`): IUCN/OBIS/NOAA-grounded registry of 13 cetacean species across 7 ocean basins (`--basin` / `--lat --lon --month` in `batch_scan.py`, Research Mode **Ocean Basin** selector).

**v1.1.0 additions:** Audio Health & DC removal (SNR, clipping, flatness,
Nyquist warnings before any verdict); Whistle Contours (tonal-ridge tracking
overlaid on the detail spectrogram); Human-in-the-Loop Verify/Reject with
verified-only Raven Pro & Audacity exports and on-device site adaptation
(`POST /adapt`); crash-resumable batch CLI (`scripts/batch_scan.py`); a
hardened public-demo mode (`DELPHINUS_PUBLIC_DEMO=1` blocks open-local and
caps uploads); and a Nyquist capture-rate ablation
(`reports/nyquist_ablation.json`). See [CHANGELOG.md](CHANGELOG.md).

Benchmark scripts (real OpenWhistle, CC BY 4.0):

```bash
python scripts/fetch_openwhistle.py
python scripts/real_benchmark.py
python scripts/real_cnn_ablation.py
python scripts/foundation_benchmark.py
```

## Key scientific & dataset references

Every citation is verified against its publisher record and states where it is
used in this codebase. Full registry (49 references, 6 categories):
[`research/references.json`](research/references.json) ·
[REFERENCES.md](research/REFERENCES.md) ·
[`research/references.bib`](research/references.bib) (BibTeX) ·
[PAPER_DATABASE.md](research/PAPER_DATABASE.md). In-app: **Benchmarks →
Scientific References & Attribution** (`GET /api/references`).

Top sources this platform depends on:

1. **Mustun et al. (2026)** — OpenWhistle dataset & benchmark (arXiv:2609.34839).
   Real-data benchmark: 480 clips / 189 sessions, 96 kHz, grouped CV.
2. **Frey (2026)** — Recording session leakage inflates accuracy in marine mammal
   call classification (EcoEvoRxiv, doi:10.32942/x2p68x). Why grouped splits are mandatory.
3. **Janik & Sayigh (2013)** — Communication in bottlenose dolphins: 50 years of
   signature whistle research (J. Comp. Physiol. A, doi:10.1007/s00359-013-0817-7).
4. **Jones et al. (2019)** — Bottlenose dolphin vocal repertoire review
   (Bioacoustics, doi:10.1080/09524622.2019.1613265).
5. **Erbe et al. (2017)** — Review of Australian/Antarctic marine mammal sounds
   (Acoustics Australia, doi:10.1007/s40857-017-0101-z); click peaks 20–150 kHz.
6. **Romeu et al. (2021)** — Low-frequency sampling rates for bottlenose dolphins
   (R. Soc. Open Sci., doi:10.1098/rsos.201598); 48 kHz / 24 kHz click recovery.
7. **Rankin et al. (2017)** — BANTER acoustic classification (Marine Mammal
   Science, doi:10.1111/mms.12381); handcrafted-feature precedent.
8. **Murphy et al. (2022)** — Residual learning for marine mammal classification
   (IEEE Access, doi:10.1109/ACCESS.2022.3220735); time-roll augmentation.
9. **Wang et al. (2017) + Lostanlen et al. (2019)** — PCEN frontend
   (ICASSP doi:10.1109/ICASSP.2017.7953242; IEEE SPL doi:10.1109/LSP.2018.2878620).
10. **Olcay et al. (2025)** — Input representation, model choice, dataset size
    (JASA, doi:10.1121/10.0036498); cross-site generalisation limits.

## Citation

```bibtex
@misc{dolphin_acoustic_intelligence,
  author = {DELPHINUS contributors},
  title  = {Dolphin Acoustic Intelligence: leakage-proof classification
            and similarity search for dolphin vocalisations},
  version = {1.2.0},
  year   = {2026},
  howpublished = {\url{https://github.com/Alphalite07/Animal-Classifier}},
  note   = {Underlying literature: research/references.json (canonical registry);
            human-readable list: research/REFERENCES.md; BibTeX: research/references.bib}
}
```

See [MODEL_CARD.md](MODEL_CARD.md), [DATASET_CARD.md](DATASET_CARD.md),
[REPRODUCIBILITY.md](REPRODUCIBILITY.md), and [CITATION.cff](CITATION.cff).
Real-data credit: OpenWhistle / dolphinteam (CC BY 4.0); Watkins Marine
Mammal Sound Database, Woods Hole Oceanographic Institution (Sayigh et al.
2016, doi:10.1121/2.0000358).
