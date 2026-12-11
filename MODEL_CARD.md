# Model Card — Dolphin Acoustic Classifier (research prototype)

## Intended use
Research evaluation of acoustic classification pipelines (call-type:
whistle / click / burst-pulse / ambient) and similarity search, on
labelled recordings with session-grouped evaluation. **Not** a field
deployment tool and **not** a species identifier.

## Training data (current build)
Simulated benchmark signals only (`datasets/synthetic.py`). No real
hydrophone recordings are included in this build; real-data ingestion is
implemented (`scripts/fetch_real_data.py`) but no real corpus was available
in the execution environment. **No dolphin performance is claimed.**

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
