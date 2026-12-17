# Experiments Log (honest results, simulated unless stated)

| ID | Experiment | Data | Result | Verdict |
|---|---|---|---|---|
| E1 | RF baseline, grouped split | Simulated (240 clips, 6 sessions) | Acc 1.000, macro-F1 1.000, ECE 0.165 | Pipeline sanity only |
| E2 | SmallCNN log-mel (pre time-roll) | Simulated | Test acc 0.925, macro-F1 0.923 [0.83,0.98], ECE 0.040 | Superseded by E4 |
| E3 | PCEN mean-pooled RF ablation | Simulated | Acc 0.625 vs log-features 1.000 | **Negative** — PCEN not adopted as default (D2) |
| E4 | SmallCNN + time-roll (Murphy 2022) | Simulated | Test macro-F1 0.667; click F1 0.00; ECE 0.242 | **Negative on synthetic**; kept, needs real-data retest (D1) |
| E5 | Leakage diagnostic RF (grouped vs random 5-fold CV) | Simulated | Grouped bal-acc 0.843 vs random 0.975 → **gap 13.25 pp** | Demonstrates Frey (2026) effect in miniature; audit passed (zero session overlap) |
| E6 | Temperature scaling (val-fitted, T≥0.25 policy) | Simulated SmallCNN val/test | T=0.25 (floor); ECE 0.242→0.250, Brier 0.473→0.500 | **Negative** on tiny val fold (n=40); AURC 0.034; no 5–10% risk threshold attainable → 0.55 abstention retained only as placeholder, must be re-derived on real data |
| E7 | McNemar RF vs SmallCNN | — | Not computed: models evaluated on non-identical splits; paired test requires shared OOF predictions | Logged as pending; `mcnemar_test` implemented + unit-tested |
| E8 | Foundation-model probing (Perch 2.0/SurfPerch/AVES) | — | Not run: Perch requires TF/Hoplite stack unavailable in this env; documented with verified references | Pending real-data phase |
| E9 | Real-data benchmark (Watkins/OpenWhistle/DCLDE) | — | Previously "not run"; ingestor + grouped CV ready | Superseded by E10–E13 (OpenWhistle run; Watkins/DCLDE still not run) |
| E10 | **Real audio**: OpenWhistle review-sample (480 clips, 189 sessions, 96 kHz, CC BY 4.0), RF grouped 5-fold CV | Real | Bal-acc 0.633, macro-F1 0.633, ECE 0.030, Brier 0.451 | Real benchmark established |
| E11 | **Real leakage diagnostic** (RF) | Real | Grouped bal-acc 0.633 vs random 0.663 → **gap +2.99 pp** (audit passed) | Much smaller than synthetic miniature (13.25 pp) and Frey species task (41 pp bal-acc gap) |
| E12 | **Real ablations** SmallCNN grouped CV | Real | log-mel 0.613 → +time-roll **0.650** (helps!); PCEN 0.615 (≈log-mel) | **Reverses E4** (time-roll hurt synthetic); PCEN mixed-negative synthetic (E3) → neutral real. Synthetic ablations do not transfer |
| E13 | **Foundation probe** OpenWhistle-Wav2Vec2.0-10pct (94.4M, 768-d, CPU) | Real | Bal-acc 0.535, ECE 0.315; McNemar vs RF p=0.0022 (**RF significantly better**) | Negative on this subset: frozen 10%-pretrained probe + mean pooling underperforms; fine-tuning / more data needed. AVES-Stage-2 attempt failed on SR handling initially, fell back cleanly |

| E14 | **Nyquist ablation** RF grouped CV (scripts/science_suite.py) | Real (480 clips) | Bal-acc 0.631 @96k → 0.648 @48k → 0.646 @24k → 0.631 @22.05k | Tonal whistles tolerate decimation; no click claims (binary whistle-vs-noise task). See reports/nyquist_ablation.json |
| E15 | **Watkins cross-dataset harness** | — | Not run: no local legally-obtained Watkins folder supplied | Ingestion-supported only; harness ready, results never fabricated. See reports/watkins_cross_dataset.json |
| E16 | **Perch 2.0 ONNX linear probe** (`justinchuby/Perch-onnx`, 1536-d, 5 s @ 32 kHz, CPU) | Real (OpenWhistle, 480 clips, 189 sessions) | **Bal-acc 0.865**, macro-F1 0.865, ECE 0.093, Brier 0.227; leakage gap **−0.21 pp**; McNemar vs RF **p = 6.84×10⁻¹⁹** (139 vs 28); 22.2 ms/clip | **Strong positive** (+21.5 pp over SmallCNN+time-roll, +33.0 pp over Wav2Vec2); confirms bioacoustic transfer learning (van Merriënboer et al. 2025) on dolphin whistles. See `reports/perch_benchmark.json` |
| E17 | **ONNX Edge Runtime CPU benchmark** (`SmallCNN`, opset 17, batch 1 & 16) | Synthetic tensor benchmark (`reports/onnx_benchmark.json`) | FP32 parity `max_abs_diff=3.81e-06`; **ONNX FP32 1.56× faster (B1) / 1.44× faster (B16)** vs PyTorch FP32 (4.73 MB); **ONNX INT8 3.9× smaller (1.21 MB)** but 0.28× (B1) / 0.51× (B16) on x86 CPU | FP32 ONNX recommended for CPU speed; dynamic INT8 trades x86 ConvInteger latency for 74.5% smaller edge footprint |

Real-data numbers from the literature (for context, NOT this project):
Frey 2026 Watkins — RF species acc 97% random → 74% tape-grouped (bal-acc
89%→49%); Perch 2.0 embeddings bal-acc 69% grouped. OpenWhistle —
wav2vec2.0-in-domain macro-F1 62.0, AVES-bio continual 64.7 (whistle-type).
