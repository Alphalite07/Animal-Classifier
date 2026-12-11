# Benchmark report — SIMULATED data only

> ⚠️ All signals in this benchmark are **synthetic** (see `datasets/synthetic.py`). These numbers validate the pipeline; they are **not** dolphin performance and must never be quoted as such. Re-run on ingested Watkins/NOAA data for scientific claims.

| Model | Accuracy | Macro F1 [95% CI] | Weighted F1 | ECE | Coverage@0.55 | Acc. when answered |
|---|---|---|---|---|---|---|
| RandomForest baseline (179-d features) | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 0.165 | 1.000 | 1.000 |
| SmallCNN (log-mel) | 0.750 | 0.667 [0.620, 0.707] | 0.667 | 0.242 | 1.000 | 0.750 |

Note: SmallCNN was retrained with literature-motivated time-roll augmentation
(Murphy et al. 2022); on simulated data this reduced test macro-F1 from 0.92
to 0.67 (click F1 → 0.00). See research/IMPLEMENTATION_DECISIONS.md (D1).

## Per-class F1

- **RandomForest baseline (179-d features)**: whistle=1.00, click=1.00, burst_pulse=1.00, ambient_noise=1.00
- **SmallCNN (log-mel)**: whistle=1.00, click=0.00, burst_pulse=1.00, ambient_noise=0.67

## Protocol
Grouped split by recording session (6 sessions), seed 42, abstention threshold 0.55. See docs/FEASIBILITY_REPORT.md for the real-data protocol.