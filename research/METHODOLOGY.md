# Methodology

## Signal chain (current implementation)

1. **Load/resample** to config SR (default 22,050 Hz) — *limitation:* real
   click energy peaks 20–150 kHz (P3, P9, P10). Whistle/burst-pulse oriented;
   ≥48 kHz minimum for click work, ≥96–192 kHz preferred (P9, P10).
2. **Band-pass 100 Hz–10 kHz** (config): removes flow/vessel rumble; must be
   widened for click-focused real data.
3. **RMS normalisation**, fixed 2.0 s centre segmentation.
4. **Features:** log-mel (64 mels, FFT 1024, hop 512) primary; PCEN variant
   available (`log_mel(mode="pcen")`, P6); MFCC-20 mean/std; spectral
   centroid/bandwidth/flatness/rolloff/ZCR (179-d vector for RF baseline —
   BANTER-style handcrafted features are the literature precedent, P4).
5. **Models:** RandomForest baseline; SmallCNN (log-mel); CNN+Transformer
   hybrid. Augmentation: SpecAugment + mixup + time-roll (P5).
6. **Splits:** grouped by recording session (never random segment splits).
7. **Metrics:** accuracy, macro/weighted F1, per-class F1, confusion matrix,
   ECE calibration, FPR, ROC/PR-AUC, bootstrap CIs, abstention coverage.

## Evaluation protocol for real-data claims

Session/site-grouped train/val/test + independent external set; ≥3 seeds;
cross-dataset generalisation (Watkins → NOAA); event-level aggregation for
species ID (P4); report calibration and abstention operating points.
Simulated-data numbers are pipeline checks only.

## Known gaps

- No event-level (multi-call) aggregator yet — required before any species claim (P4).
- No detector front-end (BANTER/PAMGuard-style) — clips are pre-segmented.
- PCEN not yet validated inside the CNN on real data (synthetic ablation negative, see IMPLEMENTATION_DECISIONS).
- No graded-continuum handling for whistle↔burst-pulse boundary cases (P2).
