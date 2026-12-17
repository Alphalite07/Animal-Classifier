# Model Card — Dolphin Acoustic Classifier & Pod Intelligence (DELPHINUS v2.0.0)

## Intended use
Research evaluation of acoustic classification pipelines (5-class repertoire:
tonal whistle / burst-pulse / feeding buzz / click train / overlapping chorus),
SIGID signature-whistle clustering, turn-taking permutation statistics,
bioacoustic syntax/information theory, multi-species transfer learning via
frozen Perch 2.0 ONNX embeddings, and ocean-basin geographic/seasonal priors.
**Not** a certified regulatory compliance tool and **never** a literal English
dolphin translator (all social/behavioral cues are literature-grounded acoustic
correlates).

## Training data (current build)
Two tracks, never mixed:
- **Simulated benchmark** (`datasets/synthetic.py`) — pipeline validation and
  the built-in one-click samples only. **No dolphin performance is claimed**
  from these.
- **Real OpenWhistle** (CC BY 4.0): 480 clips / 189 sessions / 96 kHz native,
  session-grouped 5-fold CV. Headline measured results — RandomForest
  balanced accuracy 0.633, SmallCNN + time-roll 0.650, Wav2Vec2 probe 0.535
  (McNemar vs RF p = 0.0022, negative result), and **Perch 2.0 ONNX 1536-dim
  linear probe 0.865** (macro-F1 0.865, ECE 0.093, Brier 0.227, leakage gap
  −0.21 pp, McNemar vs RF p = 6.84×10⁻¹⁹, 22.2 ms/clip CPU).
  See `research/RESULTS_TABLE.md` and `research/EXPERIMENTS.md` (E10–E17).

## Edge Runtime & Quantization (`reports/onnx_benchmark.json`)
`SmallCNN` exports to ONNX (`opset=17`, dynamic batch/time axes) via
`scripts/export_onnx.py` with FP32 numerical parity `max_abs_diff = 3.81e-06`
and runs with zero PyTorch dependency via `models/onnx_runtime.py`:
- **ONNX FP32 (4.73 MB)**: `1.78 ms/win` at batch 1 (**1.56× faster** than PyTorch FP32 `2.78 ms/win`); `0.49 ms/win` at batch 16 (**1.44× faster** than PyTorch FP32 `0.71 ms/win`).
- **ONNX INT8 dynamic (1.21 MB)**: **3.9× smaller** file size for flash-constrained edge storage, at `9.77 ms/win` (B1) / `1.39 ms/win` (B16) on desktop x86 CPU without VNNI (slower than FP32 — logged honestly).

The beginner front door is `SimpleDolphinClassifier`
(`models/beginner_model.py`): folder-labelled `.wav` files in, streaming
`predict_file` out — the logic behind the app's **Starter** preset.

## Sampling-rate limitation (critical)
Default pipeline SR = 22,050 Hz (Nyquist 11,025 Hz). Real bottlenose
echolocation clicks peak at 20–150 kHz (Erbe et al. 2017); 48 kHz recovers
~95–98% of click detections, 24 kHz misses 12–30% (Romeu et al. 2021,
doi:10.1098/rsos.201598). Production click work requires ≥48 kHz, species
work ≥96–192 kHz. The pipeline logs per-file native SR and Nyquist
truncation (Phase 2 ingestor).

## Out-of-distribution risks
- New recording sites/gear (cross-site generalisation is the known weak
  point; PCEN helps, Olcay et al. 2025 JASA doi:10.1121/10.0036498).
- Species recorded on few tapes collapse under grouped CV (Frey 2026,
  doi:10.32942/x2p68x: narwhal F1 0.91 → 0.02).
- Vessel/flow noise in low band; whistle↔burst-pulse continuum ambiguity
  (Erbe & Wei 2025).
- Model confidence is not calibrated certainty; abstention threshold must
  be re-derived per deployment via risk-coverage analysis.

## Bias / habitat shift
Training archives (Watkins) span 1949–1997 equipment; modern PAM arrays
differ spectrally. Geographic/species imbalance in archives propagates to
models. Grouped (tape/session) CV and balanced accuracy are mandatory
reporting (Frey 2026).

## Metrics reported
Accuracy, balanced accuracy, macro/weighted F1, per-class P/R/F1, macro
PR-AUC, ECE (10-bin, `[0, 1]`), multiclass Brier score (`∈ [0, 2]`, equal to
`2×` binary Brier for `K = 2` tasks — see `evaluation/metrics.py`), AURC,
exact two-sided McNemar test, and bootstrap CIs. See `research/RESULTS_TABLE.md`.

## References
Canonical keys (full verified list: `research/references.json`,
`research/REFERENCES.md`, `research/references.bib`):
`erbe2017` (click band 20–150 kHz), `romeu2021` (48/24 kHz recovery),
`olcay2025` (cross-site risk), `frey2026` (grouped CV), `erbe2025`
(continuum ambiguity), `murphy2022` (time-roll), `guo2017` (temperature
scaling), `geifman2017`/`traub2024` (abstention), `mcnemar1947` (p = 0.0022).
Reporting standards: `mitchell2019` (this card), `gebru2021` (dataset card).
