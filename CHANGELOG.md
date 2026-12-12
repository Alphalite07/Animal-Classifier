# Changelog

All notable changes to DELPHINUS are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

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
