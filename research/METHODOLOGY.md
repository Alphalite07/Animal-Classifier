# Methodology

Citations use canonical keys from [`references.json`](references.json)
(generated list: [REFERENCES.md](REFERENCES.md)). Legacy P-number tags were
retired in the verified-bibliography pass.

## Signal chain (current implementation)

1. **Load/resample** to config SR (default 22,050 Hz) — *limitation:* real
   click energy peaks 20–150 kHz (`erbe2017`, `jones2019`). Whistle/burst-pulse
   oriented; ≥48 kHz minimum for click work, ≥96–192 kHz preferred
   (`erbe2017`, `romeu2021`).
2. **Band-pass 100 Hz–10 kHz** (config): removes flow/vessel rumble; must be
   widened for click-focused real data.
3. **RMS normalisation**, fixed 2.0 s centre segmentation.
4. **Features:** log-mel (64 mels, FFT 1024, hop 512) primary; PCEN variant
   available (`log_mel(mode="pcen")`, `wang2017pcen` + `lostanlen2019`);
   MFCC-20 mean/std; spectral centroid/bandwidth/flatness/rolloff/ZCR
   (179-d vector for RF baseline — BANTER-style handcrafted features are the
   literature precedent, `rankin2017`).
5. **Models:** RandomForest baseline (`breiman2001`); SmallCNN (log-mel);
   CNN+Transformer hybrid. Augmentation: SpecAugment + mixup + time-roll
   (`murphy2022`).
6. **Splits:** grouped by recording session (never random segment splits;
   `frey2026`).
7. **Metrics:** accuracy, macro/weighted F1, per-class F1, confusion matrix,
   ECE calibration (`guo2017`), FPR, ROC/PR-AUC, bootstrap CIs (`efron1993`),
   abstention coverage (`geifman2017`, `traub2024`).

## Evaluation protocol for real-data claims

Session/site-grouped train/val/test + independent external set; ≥3 seeds;
cross-dataset generalisation (Watkins → NOAA); event-level aggregation for
species ID (`rankin2017`); report calibration and abstention operating points.
Simulated-data numbers are pipeline checks only.

## Known gaps

- No event-level (multi-call) aggregator yet — required before any species claim (`rankin2017`).
- No detector front-end (BANTER/PAMGuard-style) — clips are pre-segmented (`rankin2017`, `shiu2020`).
- PCEN not yet validated inside the CNN on real data (synthetic ablation negative, see IMPLEMENTATION_DECISIONS).
- No graded-continuum handling for whistle↔burst-pulse boundary cases (`erbe2025`).
