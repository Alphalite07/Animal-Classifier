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
| E9 | Real-data benchmark (Watkins/OpenWhistle/DCLDE) | — | **Not run** — no real audio in this environment; ingestor + grouped CV ready | Pending |

Real-data numbers from the literature (for context, NOT this project):
Frey 2026 Watkins — RF species acc 97% random → 74% tape-grouped (bal-acc
89%→49%); Perch 2.0 embeddings bal-acc 69% grouped. OpenWhistle —
wav2vec2.0-in-domain macro-F1 62.0, AVES-bio continual 64.7 (whistle-type).
