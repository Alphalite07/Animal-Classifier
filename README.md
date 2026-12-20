# DELPHINUS

[![CI](https://github.com/Alphalite07/Animal-Classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphalite07/Animal-Classifier/actions/workflows/ci.yml)
[![GitHub Pages](https://github.com/Alphalite07/Animal-Classifier/actions/workflows/pages.yml/badge.svg)](https://alphalite07.github.io/Animal-Classifier/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0EA5E9)](https://alphalite07.github.io/Animal-Classifier/)
![Version](https://img.shields.io/badge/version-2.0.0-blue)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-75%20passing-brightgreen)

**DELPHINUS v2.0.0** is an open-source cetacean communication & pod intelligence
platform for dolphin call-type decomposition, **SIGID signature-whistle voice
discovery**, statistically tested **turn-taking conversations**, **bioacoustic
syntax / information theory**, acoustic similarity search, and **leakage-proof
evaluation** (session-grouped CV), grounded in **68 peer-reviewed citations**
([research/](research/)) and accompanied by a draft software manuscript
([paper/paper.md](paper/paper.md)). Benchmarks run on both **real OpenWhistle
hydrophone audio** (CC BY 4.0) and a clearly labelled **simulated** suite used
only for controlled ablation. Social/behavioral outputs always show exact
acoustic telemetry and literature citations—**never** speculative English
translations.

![Interactive Browser Demo — 100% client-side Web Audio spectrogram, whistle contours, ocean-basin selector, and synced benchmarks](docs/screenshots/live_demo_1440.png)

*Interactive Live Demo ([alphalite07.github.io/Animal-Classifier](https://alphalite07.github.io/Animal-Classifier/)) — 100% client-side Web Audio FFT spectrograms, whistle contour tracking, `0.25×` time-expansion playback, and live synced Perch 2.0 / ONNX benchmarks.*

![Pod Intelligence — SIGID signature whistles, 2D clickable Sound Atlas, directed social graph, permutation test, and Markov/entropy syntax](docs/screenshots/pod_intelligence_1440.png)

*Pod Intelligence (`v2.0.0`) — SIGID signature whistle discovery, clickable 2D Sound Atlas, directed turn-taking social graph with permutation `p`-value, Markov transitions, and Shannon entropy (`H₁`/`H₂`).*

<details>
<summary>More screenshots (Architecture &amp; Rationale, Simple Mode, Research DSP Mode, Benchmarks)</summary>

![Architecture & Design Rationale — evidence-backed engineering decisions and end-to-end streaming flow](docs/screenshots/architecture_1440.png)

*Architecture & Design Rationale (`v2.0.0`) — why each method was chosen, backed by measured `reports/` benchmarks and peer-reviewed literature.*

![Simple mode — whistle detected: full spectrogram with the swept whistle, audio-health badge, and the plain-English verdict](docs/screenshots/simple_scanned_1440.png)

*Simple mode — whistle detected, with full spectrogram, waveform minimap, audio-health badge and plain-English verdict.*

![Research mode — DSP strip with the cyan whistle-contour overlay and full telemetry](docs/screenshots/research_dsp_1440.png)

*Research mode — DSP strip, whistle-contour overlay, telemetry, and human-in-the-loop Verify/Reject controls.*

![Benchmarks — real OpenWhistle results table with the Nyquist ablation](docs/screenshots/benchmarks_1440.png)

*Benchmarks — real OpenWhistle grouped-CV table plus the Nyquist capture-rate ablation (96/48/24/22.05 kHz).*

</details>

## Pipeline (`v2.0.0`)

```
500 MB+ Hydrophone Audio / Open-Ocean AWS S3 (Orcasound · MBARI MARS · NOAA NCEI)
  -> 4 MB Chunked Disk Streaming + Audio Health (DC Removal, SNR, Clipping, Nyquist)
  -> Zero-PyTorch ONNX Edge Runtime (Perch 2.0 ONNX 0.865 | ONNX FP32 1.56x | SmallCNN)
     + Temperature Calibration & Ocean-Basin / Seasonal Species Priors
  -> Pod Intelligence & Communication Lab:
       5-Class Repertoire | SIGID DTW Voices | 1,000x Permutation Turn-Taking Graph
       Language Laws (H1/H2, Zipf Brevity, Menzerath-Altmann, Sainburg I(lag))
       Ethogram MI/FDR Grounding | Pure-Contour FM Resynthesis
  -> Standardized Exports: Enriched Raven Pro .txt | GraphML | <25 KB Pod Passports | Segments .zip
Evaluation: StratifiedGroupKFold by recording session + leakage diagnostic (Frey 2026)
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
python -m pytest -q                          # 75 Python tests
cd web && npm test && cd ..                  # 5 TypeScript DSP/export tests
```

**Docker** (v2.0.0): `docker build -t delphinus:2.0.0 .` then
`docker run -p 8000:8000 delphinus:2.0.0`.

New to this? **[GETTING_STARTED.md](GETTING_STARTED.md)** explains the model in
3 steps (see also the in-app **Train Model** wizard). The `Research` toggle in
the top bar reveals the full DSP strip, exact telemetry, Grad-CAM, and Raven
Pro export — every metric from `research/` is unchanged.

### Full-timeline workbench & Pod Intelligence (v2.0.0)

**v2.0.0 additions (Open Cetacean Communication & Pod Intelligence):**
- **5-Class Acoustic Repertoire (`acoustics/repertoire.py`):** physics-grounded decomposition into `tonal_whistle`, `burst_pulse` (Herzing 1996), `feeding_buzz` (Au 1993), `click_train`, and `overlapping_chorus` with exact ICI, slope, pulse rate, F0 range, and literature scope notes.
- **SIGID Signature Whistle Discovery & Persistent Pod Catalog (`social/sigid.py`, `social/catalog.py`):** Sakoe–Chiba banded DTW clustering, Janik et al. (2013) repeated-bout SIGID criterion (`1–10 s` IWI), sub-variant detection, minimum acoustic pod size, and persistent naming/re-matching (`GET/POST /api/pod/catalog`).
- **Turn-Taking Conversations & Permutation Null Test (`social/conversations.py`):** call-and-response latency (`0.15–3.0 s`), vocal copying detection (King & Janik 2013), directed social graph + **GraphML export** (`GET /api/audio/{id}/social.graphml`), and a 500× shuffled-interval permutation test reporting `z_score` and empirical `p_value`.
- **Bioacoustic Syntax, Language Laws, Ethogram Grounding, Novelty & 2D Sound Atlas (`social/linguistics.py`, `social/ethogram.py`, `social/context.py`):** Markov transition matrix, Shannon `H₁`/`H₂` & redundancy, **Zipf's Law of Brevity**, **Menzerath–Altmann Law**, **Sainburg `I(lag)` MI decay** (Exponential vs. Power-law AIC), **Ethogram CSV Semantic Grounding** (Lift, `I(Motif; Behavior)` bits, exact permutation `p`, Benjamini–Hochberg FDR `q`), pure-NumPy 2D PCA Sound Atlas, behavioral context timeline, and v2-enriched Raven Pro export (`Voice_ID`, `Call_Type`).
- **Pure-Contour FM Resynthesis, Decentralized Pod Passports & Open-Ocean S3 Connector (`acoustics/resynthesis.py`, `social/passports.py`, `datasets/open_ocean.py`):** phase-continuous FM contour resynthesis (`GET /api/audio/{id}/resynthesize`, with MMPA ethics notice), compact `< 25 KB` zero-audio `.passport.json` export & cross-deployment individual re-identification (`POST /api/passports/compare`), and zero-`boto3` SSRF-allowlisted AWS Open Data connector for Orcasound, MBARI MARS, and NOAA NCEI (`scripts/fetch_ocean_clip.py`).
- **`Pod Intelligence` + `Architecture` UI Tabs, Draft Manuscript & Live Demo:** 1-click **18 s Multi-Voice Pod Dialogue** preset, clickable 2D Sound Atlas, directed social graph, interactive **Why We Chose This Architecture** tab, draft software manuscript ([paper/paper.md](paper/paper.md)), and 100% client-side GitHub Pages Live Demo ([alphalite07.github.io/Animal-Classifier](https://alphalite07.github.io/Animal-Classifier/)). Cited alongside independent field context such as Google DeepMind's DolphinGemma (2025).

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
used in this codebase. Full registry (68 references, 6 categories):
[`research/references.json`](research/references.json) ·
[REFERENCES.md](research/REFERENCES.md) ·
[`research/references.bib`](research/references.bib) (BibTeX) ·
[PAPER_DATABASE.md](research/PAPER_DATABASE.md) ·
[WILD_CASE_STUDY.md](research/WILD_CASE_STUDY.md). In-app: **Benchmarks →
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
  author = {Saravanan, Anbu},
  title  = {DELPHINUS: Open-Source Infrastructure for Leakage-Proof Cetacean Bioacoustics, ONNX Edge Inference, and Pod Communication Analysis},
  version = {2.0.0},
  year   = {2026},
  howpublished = {\url{https://github.com/Alphalite07/Animal-Classifier}},
  note   = {ORCID: https://orcid.org/0009-0009-1770-7700; underlying literature: research/references.json (canonical registry), research/REFERENCES.md, research/references.bib}
}
```

See [MODEL_CARD.md](MODEL_CARD.md), [DATASET_CARD.md](DATASET_CARD.md),
[REPRODUCIBILITY.md](REPRODUCIBILITY.md), and [CITATION.cff](CITATION.cff).
Real-data credit: OpenWhistle / dolphinteam (CC BY 4.0); Watkins Marine
Mammal Sound Database, Woods Hole Oceanographic Institution (Sayigh et al.
2016, doi:10.1121/2.0000358).

