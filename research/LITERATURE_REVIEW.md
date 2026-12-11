# Literature Review — Dolphin Acoustic Classification & Retrieval

**Scope & limitations.** Systematic web search (2026-12) across publisher and
repository sources for: dolphin vocal repertoire definitions; whistle/click/
burst-pulse acoustics; Watkins/NOAA datasets; DL classification on
spectrograms; input-representation studies. Full texts were accessible for
open-access items (Scientific Data, Royal Society Open Science, MDPI,
Scientific Reports); paywalled items (Rankin et al. JASA/MSM via USGS/NOAA
repository PDF, Olcay et al. 2025 via Southampton ePrints accepted manuscript)
were read from author/institutional copies where available. Findings below
distinguish demonstrated results from engineering recommendations. No paper
was cited from an abstract alone where a full text was obtainable.

## 1. Vocalisation categories and acoustics

Three spectrographic classes are standard for odontocetes (Erbe et al. 2017;
Erbe & Wei 2025 ch. "Odontocete Sounds"; Jones et al. 2019 review of
*Tursiops* repertoire):

- **Whistles** — tonal, constant-wave or frequency-modulated contours,
  fundamentals reported ~0.3–39 kHz across species (bottlenose signature
  whistles typically ~1–30 kHz, Di Nardo et al. 2023), durations 40 ms–4 s.
  Form the basis of signature-whistle identity signalling.
- **Echolocation clicks** — very short (10–80 µs), broadband pulses, peak
  energy typically 20–150 kHz (bottlenose on-axis bimodal peaks ~60–90 and
  110–140 kHz; off-axis recordings dominated by lower-frequency components).
  Emitted in trains, ICI ~20–180 ms.
- **Burst-pulse sounds** — rapid pulse series (~150–1050 pulses/s, 0.1–4 s),
  a few kHz to >150 kHz; lie on a continuum whistle↔burst-pulse↔click
  (ICI decreases into terminal "feeding buzz").

*Implication for this project:* a 22.05 kHz sampling rate (Nyquist 11 kHz)
**cannot represent real click energy properly**. Romeu et al. (RSOS 2021;
doi:10.1098/rsos.201598) show 48 kHz sampling recovers ~95–98% of bottlenose
click detections vs 24 kHz (70–88%), because clicks are broadband with
substantial low-frequency energy off-axis — but narrowband-high-frequency
species (e.g. *Kogia*, *Pontoporia*) need far higher rates. Recommendation:
real-data work should target ≥96–192 kHz recording (Di Nardo et al. 2023,
Scientific Data; s41597-023-02547-8, used 192 kHz) and treat the current
22.05 kHz pipeline as whistle/burst-pulse-oriented, clicks only via their
low-frequency skirt. Documented in configs + METHODOLOGY.md; default SR is
unchanged to avoid invalidating trained checkpoints.

## 2. Classification methodology

- **BANTER (Rankin et al. 2017, Marine Mammal Science; doi:10.1111/mms.12381).**
  Separate Random-Forest call classifiers per call type (50 whistle / 52
  burst-pulse / 11 click features from PAMGuard ROCCA), then an event-level
  classifier on mean class probabilities. Single-call OOB accuracy: 43%
  whistles, 49% clicks, 43% burst pulses (7 species); event-level accuracy
  84% (5 species). **Lesson: single-call species ID is intrinsically weak;
  aggregating multiple calls per event is what works.** Our current
  clip-level 4-class (call-type) task is the right granularity for the
  available labels; species ID would need event-level aggregation.
- **ResNet on Watkins (Murphy et al. 2022, IEEE Access; doi:10.1109/ACCESS.2022.3220735).**
  32-species classification on the Watkins database; best config: 512×256
  Hann-windowed spectrograms (window 1024), horizontal-roll augmentation,
  single-channel input; weighted F1 0.867 / AUC 0.928. Multi-channel inputs
  did **not** help despite more information. *Adopted:* time-roll
  augmentation added to `training/train_cnn.py`.
- **Input representation (Olcay et al. 2025, JASA 157:3017–3032; doi:10.1121/10.0036498).**
  Three offshore sites, 4 classes (delphinid tonal, delphinid clicks,
  vessels, ambient). A shallow custom CNN with mel+PCEN (MS-PCEN) beat
  ResNet by 12.5% accuracy at small data sizes and generalised best across
  sites; representation mattered less as data grew. *Adopted as an option:*
  `log_mel(..., mode="pcen")` implemented; see ablation below.
- **Deep detectors generalise across regions (Shiu et al. 2020, Sci Rep;
  doi:10.1038/s41598-020-57549-y):** right-whale upcall DNNs trained
  regionally generalised across years/range with orders-of-magnitude lower
  false positives than traditional detectors. Supports grouped
  (session/site) evaluation over random splits — already our protocol.
- **Spectrogram format matters (Merchan et al. 2020, MDPI Appl. Sci.
  10:3286):** binary/log spectrograms with dropout reached 92–99% on manatee
  calls; pyramidal CNN faster. Supports our log-amplitude choice.

## 3. Datasets

- **Watkins Marine Mammal Sound Database** — ~2,000 recordings, >15,000
  annotated clips, >60 species, 7 decades (Sayigh et al. 2016, Proc. Mtgs.
  Acoust. 27:040013; doi:10.1121/2.0000358). Access: free for
  personal/academic use, credit required, commercial use prohibited; now
  held with the New Bedford Whaling Museum. Species-level, professionally
  identified labels. Best available real corpus; heterogeneous recording
  quality/sample rates (documented limitation).
- **Bottlenose trawling-interaction dataset (Di Nardo et al. 2023)** —
  WAV, 192 kHz/16-bit, hydrophone SQ26-05 (10 Hz–96 kHz); whistles, clicks,
  pulse sounds. Caveat: hydrophone sensitivity dips −5 dB at 30–40 kHz.
- NOAA/DOSITS educational resources: useful for pipeline bring-up;
  per-item licences vary.

## 3b. Leakage, benchmarks, and foundation models (2025–2026 additions)

- **Session leakage (Frey 2026, EcoEvoRxiv, doi:10.32942/x2p68x; preprint).**
  On 4,761 Watkins clips (148 tapes, 9 Arctic/subarctic + widespread spp.):
  RF species accuracy 97% (random) → 74% (tape-grouped), balanced accuracy
  89% → 49%. Losses concentrated in few-tape species (narwhal F1 0.91→0.02).
  BirdNET/Perch 2.0 embeddings did best grouped (bal-acc 66%/69%) yet were
  still inflated 26–28 pp by random splits. *Implemented:* StratifiedGroupKFold
  by tape/session, automated audit, and a grouped-vs-random diagnostic that
  reports the gap (our simulated miniature: 13.25 pp, E5 in EXPERIMENTS.md).
- **OpenWhistle (Mustun et al. 2026, arXiv:2609.34839).** ~180k whistles /
  114 h / 5 identified bottlenose individuals (2019–2024); 8,354 expert
  whistles in 10 types (7 signature). Session-level splits; bootstrap
  (N=1000) uncertainty. In-domain wav2vec2.0/AVES pretraining beat off-the-
  shelf AVES-bio (macro-F1 54.4) — continual AVES-bio reached 64.7.
  *Status here:* adapter documented; not ingested (licence/check in card).
- **Perch 2.0 (Burns et al. 2025, arXiv:2512.03219).** 1536-d, 32 kHz, 5 s
  windows; best few-shot transfer to DCLDE 2026 orca ecotypes, NOAA PIPAN
  whales, ReefSet dolphins among tested embeddings. SurfPerch =
  Perch+reef data (Williams et al.); AVES-bio 768-d general-audio (Hagiwara
  2023). *Status here:* not wired in — Perch needs TensorFlow/Hoplite;
  documented honestly in REPRODUCIBILITY.md. NatureLM-audio (Robinson et
  al. 2025, arXiv:2411.07186) is an audio-language model benchmarked on
  BEANS-Zero; text-query use on underwater audio remains unvalidated here.
- **DCLDE 2022 Oahu (HICEAS, doi:10.25921/e12p-gj65).** Towed-array PAM with
  PAMGuard annotations; ~4 TB FLAC — adapter only in this environment.

## 3c. Calibration and abstention

Temperature scaling (Guo et al. 2017) fits one T by validation NLL and
preserves argmax/ordering. Selective classification (Geifman & El-Yaniv
2017) evaluates the risk-coverage curve; AURC summarises it, Traub et al.
(NeurIPS 2024) propose AUGRC and argue fixed thresholds are flawed.
*Implemented:* `evaluation/calibration.py` (T≥0.25 policy, val-only fit),
risk-coverage/AURC, target-risk threshold derivation. On our small
simulated val fold temperature scaling did NOT help (E6) — logged, not hidden.

## 4. What the literature does NOT support

- Any off-the-shelf pretrained model (YAMNet/PANNs/BEATs/AST/CLAP/BirdNET)
  identifying dolphin vocalisations — all trained on airborne/general or
  bird audio. Fine-tuning on real underwater data is required.
- Species ID from a single isolated call at high accuracy (BANTER: 43–49%).
- Random segment-wise train/test splits (leakage inflates results).
