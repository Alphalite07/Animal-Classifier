# Changelog

All notable changes to DELPHINUS are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [2.0.0] — 2026-12-18

**The Open Cetacean Communication & Pod Intelligence Platform** — evolving DELPHINUS from a BirdNET-parity acoustic classifier into a full open-source workbench for individual voice discovery, statistically tested turn-taking conversations, bioacoustic syntax/information theory, behavioral context tracking, and an interactive client-side GitHub Pages live demo.

### Added

- **5-Class Acoustic Repertoire (`acoustics/repertoire.py`)**: deterministic physics-grounded decomposition into `tonal_whistle`, `burst_pulse` (Herzing 1996), `feeding_buzz` (Au 1993), `click_train`, and `overlapping_chorus`, returning exact ICI, ICI slope, pulse rate, F0 range, overlap count, and literature-grounded scope notes (zero speculative English translations).
- **SIGID Signature Whistle Discovery & Persistent Pod Catalog (`social/sigid.py`, `social/catalog.py`)**: Sakoe–Chiba banded DTW (`O(N·w)`), silhouette-guided clustering, Janik et al. (2013) SIGID repeated-bout criterion (`>= 3` matches at `1–10 s` IWI), sub-variant detection, minimum acoustic pod size, and persistent catalog (`data/pod_catalog/`, `GET/POST/DELETE /api/pod/catalog`).
- **Turn-Taking Conversations, Vocal Copying & Permutation Null Test (`social/conversations.py`)**: `0.15–3.0 s` call-and-response exchange detection, vocal copying / contour matching (King & Janik 2013), directed social interaction graph with **GraphML export** (`GET /api/audio/{id}/social.graphml`), 500× shuffled-interval permutation null test (`z_score`, empirical `p_value`), and evidence-backed chronological transcript.
- **Bioacoustic Syntax, Information Theory, Novelty & 2D Sound Atlas (`social/syntax.py`, `social/context.py`)**: first-order Markov transition matrix, recurring motifs, Shannon entropy `H₁`, conditional entropy rate `H₂` (`0 <= H₂ <= H₁ <= log2(K)`), normalized redundancy, Zipf rank-frequency slope, novelty outlier scoring, pure-NumPy 2D PCA Sound Atlas, behavioral context timeline, and v2-enriched Raven Pro export (`GET /api/audio/{id}/raven-v2` with `Voice_ID` and `Call_Type`).
- **`Pod Intelligence` UI Tab (`web/src/components/PodIntelligence.tsx`) & Upgraded Live Demo (`web/src/demo/browserPodIntelligence.ts`)**: 1-click **18 s Multi-Voice Pod Dialogue** preset, clickable 2D Sound Atlas (plays exact call at `1×`/`0.25×`), Pod Conversation Feed, directed social graph, Markov heatmap, Zipf plot, and 100% client-side GitHub Pages support.
- **Language Laws, Ethogram Grounding, FM Resynthesis, Pod Passports, Open-Ocean S3 & JOSS Paper**:
  - `social/linguistics.py`: Zipf's Law of Brevity, Menzerath–Altmann Law, and Sainburg et al. (2019) bias-corrected long-range MI decay `I(lag=k)` with Exponential vs. Power-law AIC comparison.
  - `social/ethogram.py` (`POST /api/audio/{id}/ethogram`): timestamped CSV semantic grounding with Lift, `I(Motif; Behavior)` bits, exact Phipson–Smyth permutation `p`, and Benjamini–Hochberg FDR `q`-values.
  - `acoustics/resynthesis.py` (`GET /api/audio/{id}/resynthesize`): phase-continuous pure-contour FM whistle resynthesis with raised-cosine fades and mandatory MMPA ethics notice.
  - `social/passports.py` (`GET /api/audio/{id}/passport`, `POST /api/passports/compare`): `< 25 KB` zero-audio Acoustic Pod Passports with cross-deployment DTW re-identification and dialect distance matrix.
  - `datasets/open_ocean.py` + `scripts/fetch_ocean_clip.py` (`GET /api/ocean/stations`, `/recordings`, `POST /api/ocean/import`): SSRF-allowlisted zero-`boto3` AWS S3 Open Data connector for Orcasound, MBARI MARS, and NOAA NCEI.
  - `web/src/components/DesignRationale.tsx` (`Architecture` tab) and JOSS submission manuscript (`paper/paper.md` + `paper/paper.bib`).
- **15 Newly Web-Verified Peer-Reviewed Citations**: `janik2013sigid`, `king2013pnas`, `quick2012`, `herzing1996`, `kershenbaum2016`, `sainburg2019`, `ferrericancho2013`, `altmann1980`, `shannon1948`, `sakoe1978`, `phipson2010`, `benjamini1995`, `orcasound2024`, `mbarimars2024`, and `dolphingemma2025` — **68 verified citations** total.
- **v2.0 Communication Math & API Tests (`tests/test_v20_pod_intelligence.py`)**: test suite grows 58 → **73 passing tests** (`0 failed, 0 skipped`).

### Changed

- Version bumped consistently to `2.0.0` across `api/main.py`, `run.py`, `web/package.json`, `Dockerfile`, `CITATION.cff`, `.zenodo.json`, `MODEL_CARD.md`, `README.md`, and `docs/DEPLOYMENT.md`.

## [1.2.0] — 2026-12-18

BirdNET-Analyzer feature parity for marine bioacoustics: streaming Bulk Segment Slicer, zero-PyTorch ONNX Edge Runtime, Google Perch 2.0 ONNX bioacoustic backbone, multi-species cetacean interface, and ocean-basin/seasonal geographic prior filtering.

### Added

- **Bulk Segment Slicer (Pillar 1)**:
  - `scripts/extract_segments.py` — low-RAM streaming clip extractor (BirdNET `segments.py` equivalent) reading `.jsonl` (`batch_scan.py`), `.csv`, or Raven Pro `.txt` tables via `soundfile.SoundFile.seek` + `read`, writing confidence-prefixed `<label>/<conf>_<stem>_<start>s.wav` clips and `segments_manifest.csv` (timestamps, confidence, SNR, MD5) with padding, bandpass, time-expansion, verified-only filtering, and corrupt-file skipping.
  - `GET /api/audio/{id}/segments.zip` + one-click **`Export Segments (.zip)`** button in the workbench (with `Verified only` toggle in Research Mode and safe caps under `DELPHINUS_PUBLIC_DEMO=1`).
- **ONNX Export & Zero-PyTorch Edge Runtime (Pillar 2)**:
  - `scripts/export_onnx.py` — exports `SmallCNN` to ONNX (`opset=17`, dynamic batch/time axes) with automated FP32 parity assertion (`max_abs_diff = 3.81e-06 < 1e-4`), optional dynamic INT8 quantization (`--quantize int8`), `.meta.json` SHA-256 provenance, and real CPU benchmarking (`reports/onnx_benchmark.json`).
  - `models/onnx_runtime.py` — `OnnxAcousticClassifier` using only `numpy` + `onnxruntime` (zero PyTorch dependency).
  - Measured CPU speed (SmallCNN): **ONNX FP32 is 1.56× faster at batch 1 (`1.78 ms/win` vs `2.78 ms/win`) and 1.44× faster at batch 16 (`0.49 ms/win` vs `0.71 ms/win`)** than PyTorch FP32; **ONNX INT8 cuts model size 3.9× (`4.73 MB → 1.21 MB`)** while running slower on desktop x86 CPU without VNNI (`9.77 ms/win` B1, `1.39 ms/win` B16 — logged honestly).
  - Wired `--runtime auto|onnx|torch` into `scripts/batch_scan.py` and exposed active `runtime` (`onnx-cpu` / `torch-cpu` / `sklearn`) in `GET /api/health`.
- **Multi-Species Cetacean Backbone + Ocean-Basin Prior Filter (Pillar 3)**:
  - `models/perch_onnx.py` + `scripts/benchmark_perch.py` — pure-ONNX Google Perch 2.0 (`justinchuby/Perch-onnx`, 5 s @ 32 kHz, 1536-dim embeddings, lazy download to `~/.cache/delphinus/models/`). Real OpenWhistle 5-fold session-grouped CV reaches **0.865 balanced accuracy**, **0.865 macro-F1**, **0.093 ECE**, **0.227 Brier**, **−0.21 pp leakage gap**, McNemar **p = 6.84×10⁻¹⁹** vs RF (`22.2 ms/clip` CPU).
  - `models/multispecies.py` — unified `CetaceanBackbone` interface (`OpenWhistleBinaryBackbone`, `Perch2OnnxProbeBackbone`, `GoogleMultispeciesWhaleBackbone`, `CustomMultispeciesBackbone`).
  - `data/cetacean_basins.json` + `evaluation/ocean_filter.py` — IUCN/OBIS/NOAA-grounded registry of 13 cetacean species across 7 ocean basins with seasonal presence (`year_round`/`summer`/`winter`/`migratory`), soft weighting / hard masking (always preserving `raw_probs`), `--basin`/`--lat`/`--lon`/`--month` in `scripts/batch_scan.py`, `GET /api/basins`, `GET /api/basins/priors`, and an unobtrusive **Ocean Basin / Region** selector in Research Mode.
- **Interactive Live Demo on GitHub Pages (`.github/workflows/pages.yml` + `web/src/demo/browserAudioEngine.ts`)**:
  - Dual-target Vite build (`npm run build` for FastAPI, `npm run build:pages` for static GitHub Pages with `base: "./"` and `VITE_DEMO_MODE=static`) plus `scripts/sync_demo_data.py` syncing all 9 verified JSON benchmark reports, all 53 citations, and the 7-basin registry.
  - 100% client-side browser audio engine: 3 synthesized 48 kHz presets, drag-and-drop `AudioContext.decodeAudioData`, radix-2 FFT + Hann-window spectrograms, whistle contour ridge tracking, DC-removed Audio Health, real `0.25×`/`0.5×`/`1.0×` Web Audio playback with true original timestamps, and Blob downloads (Raven Pro, Audacity, JSON, Clip `.wav`).
- **Math, Acoustic Physics & Research Gold-Standard Audit (`tests/test_science_invariants.py`)**:
  - Fixed DC-offset bias in `preprocessing/audio_health.py` (AC RMS, SNR, and STFT diagnostics now run on DC-removed signal while still reporting raw `dc_offset` and `clipping_pct`).
  - Verified zero-leakage fold isolation in `scripts/benchmark_perch.py` (`audit_sessions`), documented multiclass Brier score `[0, 2]` convention explicitly in `evaluation/metrics.py` & `MODEL_CARD.md`, and added 7 invariant tests bringing the suite to **65 passing tests** (`0 failed, 0 skipped`).
- **References & Metadata Sync (Pillar 4)**:
  - Added 4 verified citations (`vanmerrienboer2025`, `kahl2021`, `harvey2024whale`, `onnxruntime2021`) — **53 verified citations** synced across `research/references.json`, `references.bib`, `REFERENCES.md`, and `PAPER_DATABASE.md`.

### Changed

- Version bumped consistently to `1.2.0` across `api/main.py`, `run.py`, `web/package.json`, `Dockerfile`, `CITATION.cff`, `.zenodo.json`, `MODEL_CARD.md`, and `README.md`.

## [1.1.0] — 2026-12-13

Publication-grade upgrade: audio-health diagnostics, whistle contours,
human-in-the-loop review, a crash-resumable batch CLI, science suites on
real OpenWhistle data, and a public-demo security mode.

### Added

- **Audio health (Pillar 4)**: `preprocessing/audio_health.py` — SNR,
  clipping %, DC offset (with automatic DC removal in `preprocess()` and the
  scan path), spectral flatness, bandwidth, plain-English warnings.
  `GET /api/audio/{id}/health` + a ⚠ badge in the workbench.
- **Whistle contours (Pillar 5)**: `preprocessing/contours.py` tonal-ridge
  tracking; `GET /api/audio/{id}/contour`, cyan overlay on the spectrogram
  with median-F0 telemetry.
- **Human-in-the-loop (Pillar 3)**: per-event ✓ Verify / ✗ Reject persisted
  to `data/hitl/<audio_id>.json`; verified-only Raven + Audacity label
  exports; `POST /api/audio/{id}/adapt` retrains the starter RF on confirmed
  clips with an honest hold-out accuracy.
- **Science (Pillars 1–2)**: `scripts/science_suite.py` — full OpenWhistle
  registry (480 rows, sha256, session/onset/offset),
  `python scripts/science_suite.py --registry --all`; **Nyquist ablation**
  (real numbers in `reports/nyquist_ablation.json`: RF grouped bal-acc
  0.631 @96k → 0.648 @48k → 0.646 @24k → 0.631 @22.05k — tonal whistles
  tolerate decimation), and an honest Watkins cross-dataset harness
  (`reports/watkins_cross_dataset.json` = unavailable without a local
  folder; no Watkins results fabricated).
- **Batch CLI (Pillar 6)**: `scripts/batch_scan.py` — crash-resumable JSONL
  scanner (path+size+mtime keys, fsync per row, resume skips finished files).
- **Security (Pillar 7)**: `DELPHINUS_PUBLIC_DEMO=1` disables open-local
  (403 with a clear message); expanded `GET /api/health` (weights provenance,
  mode flags, reference count). `.zenodo.json` + HF Spaces guide in
  `docs/DEPLOYMENT.md`.

### Changed

- Version `1.1.0` across API, `run.py`, web bundle, `CITATION.cff`
  (date-released 2026-12-13), and README. Test suite grows 38 → 49.

## [1.0.0] — 2026-12-12

First production release: a full-timeline listen-and-detect workbench for
hours-long hydrophone recordings.

### Fixed (the "4-second trap")

- A 29-minute recording now opens on the **full timeline** (Fit All), not a
  4-second window. The spectrogram is multi-resolution: wide spans come from
  a peak-preserving, max-pooled overview pyramid (built once during the scan,
  ≤ ~1,400 time columns at any zoom-out); tight spans (≤ 60 s) read exact
  frames. A 0.4 s whistle survives even at full-recording zoom-out.
- Continuous playback from **any** timestamp (e.g. 14:22 onward) via seamless
  30 s chunks with lookahead prefetch — no more being trapped in a 4-second
  clip. Playhead stays synced on both the minimap and the spectrogram.
- The whole-recording summary is now strictly separate from the
  selected-window/moment verdict: a 29-minute recording can no longer be
  labelled "Mostly Ocean Noise" from a silent opening window.

### Added

- **Minimap brush**: full-recording waveform with amber detection ticks;
  drag to pan, drag edges to resize, click to jump. Zoom presets
  (Fit All / 5m / 1m / 15s / 4s), −/+ buttons, arrow-key pan, wheel-zoom at
  the cursor, drag-box zoom, double-click reset, and the **?** shortcuts
  popover (Space, ←/→, +/−, 0, [ ] prev/next call).
- **Streaming playback controls**: 1.0× / 0.5× / 0.25× true time-expansion
  (ultrasonic whistles become audible), server-side "Clean Ocean Noise"
  bandpass, 5 ms raised-cosine fades at chunk joins (no clicks).
- **Upload progress with cancel** (byte-level XHR) and **Cancel Scan**
  (server-side job cancellation via SSE), plus a full-file Raven Pro export.
- Merged detection bouts; sort moments by confidence or time.
- **Edge-case hardening**: stereo/multi-channel mixdown, 24/32-bit and
  44.1–384 kHz files, silent files, ultra-short (< 0.5 s) files, and
  corrupt/unsupported files now return clean JSON errors (400/415) instead
  of 500 tracebacks. Temp uploads get a 24 h TTL sweep and an explicit
  `DELETE /api/audio/{id}` (local-path user files are never deleted).
- File-switch isolation (no ghost streams or stale verdicts), Simple ↔
  Research state preservation, model-switch refresh, same-file re-upload
  fix, and a React Error Boundary.
- Train wizard end-to-end with path validation, activation, and **Reset to
  Default Model**.
- **Verified bibliography & attribution system** (49 references, 6 categories):
  canonical registry `research/references.json` → generated `references.bib`,
  `REFERENCES.md`, `PAPER_DATABASE.md` via `scripts/sync_references.py`;
  `CITATION.cff` (CFF 1.2.0) core `references:`; **Benchmarks → Scientific
  References & Attribution** panel (category pills, search, Copy BibTeX, .bib
  download) served by `GET /api/references` + `GET /api/references/bibtex`,
  linked from the System drawer. Every citation web-verified (DOI/arXiv/URL)
  with a `used_in` codebase location; 7 new tests (38 total).
- Simple/Research modes with state preservation and the beginner front door
  `SimpleDolphinClassifier` (`models/beginner_model.py`); real OpenWhistle
  audio benchmarks alongside the clearly-labelled simulated suite.
- Release packaging: polished `run.py` (`--host/--port/--open`), multi-stage
  `Dockerfile` + `.dockerignore`, this changelog, and consistent `1.0.0`
  versioning across the API, web bundle, citation file, System drawer, and
  README.

### Research integrity

- No research numbers changed: the real OpenWhistle results in `reports/`
  (480 clips / 189 sessions; Random Forest 0.633, SmallCNN + time-roll
  0.650, PCEN 0.615, foundation probe 0.535, McNemar p = 0.0022, leakage
  gap +2.99 pp) are served verbatim. Simulated presets remain labelled
  simulated.

## [0.3.0] — 2026-12-12

- Replaced the Streamlit UI with a React + FastAPI streaming app
  (`python run.py`), Simple mode by default with a Research toggle;
  streaming upload/open-local, SSE scanning, windowed spectrogram/clip,
  train/simple, benchmarks, and one-click samples.
- Added `models/beginner_model.py` (`SimpleDolphinClassifier`) and the
  guided Train Model wizard.
- Preserved legacy `/health` and `/search`; real OpenWhistle benchmarks
  and negative-result reporting kept intact.

[1.1.0]: https://github.com/Alphalite07/Animal-Classifier/releases/tag/v1.1.0
[1.0.0]: https://github.com/Alphalite07/Animal-Classifier/releases/tag/v1.0.0
[0.3.0]: https://github.com/Alphalite07/Animal-Classifier/releases/tag/v0.3.0
