# Implementation Decisions (research-driven)

| # | Decision | Evidence | Implementation | Outcome |
|---|---|---|---|---|
| D1 | Add time-roll (horizontal shift) augmentation | Murphy et al. 2022 (P5): horizontal roll in best Watkins config | `training/train_cnn.py` rolls SpecAugmented log-mel along time ±8 frames | Retrained SmallCNN on simulated data: test macro-F1 0.92 → 0.67 (click F1 0.82 → 0.00). **Negative on synthetic data** — synthetic clicks are position-sensitive artefacts; kept (literature-supported for real data) but flagged: must re-validate on real recordings before any claim |
| D2 | Implement PCEN mel option | Olcay et al. 2025 (P6): MS-PCEN best cross-site | `log_mel(mode="pcen")` in `feature_extraction/features.py` | Ablation (RF on PCEN mean-pooled vs 179-d log features, grouped split): PCEN acc 0.625 vs log 1.000 on synthetic. **Not adopted as default**; kept optional pending real-data CNN validation (P6 effect is cross-site, which synthetic sessions may not model) |
| D3 | Document 22.05 kHz limitation; recommend ≥48 kHz (clicks), ≥96 kHz (species) | Romeu et al. 2021 (P10); Di Nardo et al. 2023 (P9); Erbe et al. (P3) | Config note + METHODOLOGY.md; SR unchanged to keep checkpoints valid | No code change to default; UI System page states limitation |
| D4 | Keep clip-level call-type task; defer species ID | Rankin et al. 2017 (P4): call-level 43–49%, event-level 84% | No species head added | Species claims blocked until event aggregator + real labels exist |
| D5 | Keep session-grouped splits; forbid random splits | Shiu et al. 2020 (P7) generalisation | Existing `grouped_split` retained; UI states protocol | Unchanged |
| D6 | Keep single-channel log-mel; do not add multi-channel | Murphy et al. 2022 (P5): multi-channel did not help | No change | Unchanged |
| D7 | Pretrained models: feature-extractor/fine-tune only, no dolphin claims | Verified registry (AudioSet/bird training) | `models/pretrained.py` unchanged; UI wording tightened | Unchanged |
