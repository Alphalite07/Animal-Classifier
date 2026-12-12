# Model Card — Dolphin Acoustic Classifier (research prototype)

## Intended use
Research evaluation of acoustic classification pipelines (call-type:
whistle / click / burst-pulse / ambient) and similarity search, on
labelled recordings with session-grouped evaluation. **Not** a field
deployment tool and **not** a species identifier.

## Training data (current build)
Two tracks, never mixed:
- **Simulated benchmark** (`datasets/synthetic.py`) — pipeline validation and
  the built-in one-click samples only. **No dolphin performance is claimed**
  from these.
- **Real OpenWhistle** (CC BY 4.0): 480 clips / 189 sessions / 96 kHz native,
  session-grouped 5-fold CV. Headline measured results — RandomForest
  balanced accuracy 0.633, SmallCNN + time-roll **0.650**, foundation probe
  0.535 (McNemar vs RF p = 0.0022, a negative result), leakage gap +2.99 pp.
  See `research/RESULTS_TABLE.md` and `research/EXPERIMENTS.md` (E10–E13).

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
PR-AUC, ECE, Brier score, AURC, bootstrap CIs. See research/RESULTS_TABLE.md.

## References
Canonical keys (full verified list: `research/references.json`,
`research/REFERENCES.md`, `research/references.bib`):
`erbe2017` (click band 20–150 kHz), `romeu2021` (48/24 kHz recovery),
`olcay2025` (cross-site risk), `frey2026` (grouped CV), `erbe2025`
(continuum ambiguity), `murphy2022` (time-roll), `guo2017` (temperature
scaling), `geifman2017`/`traub2024` (abstention), `mcnemar1947` (p = 0.0022).
Reporting standards: `mitchell2019` (this card), `gebru2021` (dataset card).
