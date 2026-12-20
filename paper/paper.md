---
title: 'DELPHINUS: Open-Source Infrastructure for Leakage-Proof Cetacean Bioacoustics, ONNX Edge Inference, and Pod Communication Analysis'
tags:
  - Python
  - TypeScript
  - marine bioacoustics
  - passive acoustic monitoring
  - cetacean communication
  - ONNX
  - signature whistles
authors:
  - name: Anbu Saravanan
    orcid: 0009-0009-1770-7700
    corresponding: true
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 20 December 2026
bibliography: paper.bib
---

# Summary

Passive acoustic monitoring (PAM) of cetaceans generates multi-terabyte hydrophone archives containing communication whistles, echolocation click trains, burst-pulse packets, and overlapping group vocalizations. Yet researchers working with long marine recordings face a fragmented software ecosystem: desktop spectrogram editors lack reproducible machine-learning evaluation, deep-learning research scripts frequently suffer from recording-session data leakage, and few open tools bridge acoustic classification with quantitative communication analysis.

**DELPHINUS** (`v2.0.0`) is an open-source, streaming-first platform for marine bioacoustics combining: (1) a low-RAM FastAPI and React Canvas workbench capable of navigating 500 MB–2 GB recordings via peak-preserving multi-resolution spectrogram pyramids and time-expanded playback (`0.25×` / `0.5×` / `1.0×`); (2) leakage-proof session-grouped evaluation and zero-PyTorch ONNX Runtime edge inference (supporting both `SmallCNN` and Google Perch 2.0 ONNX); (3) BirdNET-parity batch scanning, bulk segment slicing, and ocean-basin/seasonal species prior filtering; and (4) a **Pod Intelligence** suite implementing 5-class acoustic repertoire decomposition, Sakoe–Chiba DTW SIGID signature-whistle discovery, 1,000× permutation-tested turn-taking graphs, quantitative language-law diagnostics, ethogram semantic grounding, pure-contour FM resynthesis, and compact (`< 25 KB`) decentralized Acoustic Pod Passports. A unified dual-target Vite build also compiles a 100% client-side interactive browser demo for GitHub Pages.

# Statement of need

Marine bioacoustics faces three persistent methodological barriers that directly motivate DELPHINUS:

1. **Recording-session leakage and uncalibrated benchmarks.** Randomly splitting clips across train and test folds leaks hydrophone noise floors, propagation channels, and individual vocal identities, inflating reported accuracy by up to 28–41 percentage points [@frey2026]. Reproducible bioacoustic software must enforce session-grouped cross-validation, report calibration metrics (Expected Calibration Error and Brier score), and log negative or neutral ablations openly.
2. **Memory and runtime bottlenecks on real PAM archives.** Field deployments produce hours-long 48–256 kHz recordings that cannot be loaded wholesale into memory, while edge hydrophone nodes (e.g., Raspberry Pi) cannot easily carry heavy PyTorch stacks.
3. **Lack of falsifiable, open communication-analysis tools.** Studying signature whistles [@janik2013sigid], vocal addressing [@king2013pnas], and vocal sequence structure [@kershenbaum2016; @sainburg2019] requires deterministic acoustic physics, permutation null tests [@phipson2010], false-discovery-rate control [@benjamini1995], and standardized exports (Raven Pro selection tables, GraphML social networks, and privacy-safe Pod Passports)—without speculative natural-language "translation" claims.

# State of the field

Desktop bioacoustics tools such as Raven Pro [@cornellraven] and PAMGuard excel at interactive spectrogram inspection and hardware-triggered detection, while BirdNET [@kahl2021] established a widely adopted open workflow for avian monitoring with bulk segment extraction and geographic/seasonal species priors. Recent foundation models including Perch 2.0 [@vanmerrienboer2025; @burns2025] and Google's Multispecies Whale model [@harvey2024whale] demonstrate strong bioacoustic transfer learning, and Google DeepMind's DolphinGemma [@dolphingemma2025] highlights growing interest in cetacean sequence modeling.

**Build vs. contribute rationale:** Existing tools address pieces of this workflow in incompatible ecosystems: Raven Pro is closed-source desktop Java software, BirdNET targets avian species at 48 kHz without cetacean contour tracking or social-network statistics, and foundation-model repositories ship inference notebooks rather than streaming PAM workbenches or session-leakage harnesses. Rather than retrofitting marine-specific contour physics, 500 MB+ HTTP range streaming, and statistical turn-taking/language-law analytics into an avian CLI or closed desktop editor, DELPHINUS was designed from the ground up as a unified, MIT-licensed marine bioacoustics platform that interoperates cleanly with existing standards via Raven Pro `.txt`, Audacity `.txt`, GraphML, and ONNX exports.

# Software design

## Streaming DSP, Zero-PyTorch Edge Runtime, and Trade-Offs

DELPHINUS separates low-RAM audio I/O from inference and interactive visualization. Uploads stream to disk in 4 MB chunks, detection scans read 10 s blocks via `soundfile`, and spectrograms use peak-preserving multi-resolution pyramids so brief whistles remain visible at full-recording zoom without exhausting browser or server memory. Prior to any classification verdict, DELPHINUS removes DC offsets and runs Audio Health diagnostics (AC SNR, clipping rate, spectral flatness, and Nyquist truncation warnings).

To support low-power field deployments without PyTorch, `SmallCNN` exports to ONNX (`opset=17`, dynamic batch/time axes) with automated FP32 parity verification (`max_abs_diff = 3.81e-06 < 1e-4`). On CPU (`reports/onnx_benchmark.json`), zero-PyTorch **ONNX FP32** (`4.73 MB`) achieves **1.56× speedup** at batch 1 (`1.78 ms/win` vs. PyTorch `2.78 ms/win`) and **1.44× speedup** at batch 16 (`0.49 ms/win` vs. `0.71 ms/win`), while dynamic **ONNX INT8** reduces model size **3.9×** (`1.21 MB`) at slower x86 non-VNNI latency (`9.77 ms/win` B1, documented transparently rather than hidden).

## Modular Pod Intelligence and Statistical Invariants

Communication analysis is decomposed into independent, deterministic Python modules (`acoustics/`, `social/`, `evaluation/`, `datasets/`) mirrored in TypeScript for the static browser demo:

- **5-Class Physical Repertoire (`acoustics/repertoire.py`):** separates `tonal_whistle`, `burst_pulse` [@herzing1996], `feeding_buzz` [@au1993], `click_train`, and `overlapping_chorus`, using hydrophone gain normalization for quiet (`−80 dBFS`) field recordings.
- **SIGID Discovery & Pod Catalog (`social/sigid.py`, `social/catalog.py`):** symmetric Sakoe–Chiba banded DTW [@sakoe1978] with Janik et al. (2013) repeated-bout SIGID classification (`1–10 s` IWI).
- **Turn-Taking & Permutation Null Tests (`social/conversations.py`):** detects `0.15–3.0 s` call-and-response exchanges and vocal copying [@king2013pnas; @quick2012], exports directed GraphML networks, and runs a 1,000× shuffled-interval permutation test using the exact Phipson–Smyth formula $p = (b + 1)/(m + 1)$ [@phipson2010].
- **Quantitative Language Laws & Ethogram Grounding (`social/linguistics.py`, `social/ethogram.py`):** computes Markov transitions, Shannon entropy rates ($0 \le H_2 \le H_1 \le \log_2 K$) [@shannon1948], Zipf's law of brevity [@ferrericancho2013], Menzerath–Altmann scaling [@altmann1980], bias-corrected long-range mutual information decay $I(\text{lag}=k)$ comparing exponential vs. power-law AIC [@sainburg2019], and Benjamini–Hochberg FDR-controlled ethogram semantic lift [@benjamini1995].
- **Pure-Contour FM Resynthesis, Pod Passports & Open-Ocean S3 Connector (`acoustics/resynthesis.py`, `social/passports.py`, `datasets/open_ocean.py`):** phase-continuous FM contour reconstruction (with explicit MMPA ethics notices prohibiting unpermitted wild playback), `< 25 KB` zero-audio `.passport.json` files for cross-deployment individual re-identification, and an SSRF-allowlisted zero-`boto3` public AWS Open Data connector for Orcasound [@orcasound2024], MBARI MARS [@mbarimars2024], and NOAA NCEI archives.

# Research impact statement

DELPHINUS provides a reproducible, leakage-audited benchmark reference and an immediately usable field workbench for marine bioacousticians. On the real **OpenWhistle** review-sample corpus [@openwhistle2026] (480 clips, 189 recording sessions, 96 kHz native, CC BY 4.0) evaluated strictly under 5-fold `StratifiedGroupKFold` by `session_id` with an explicit zero-overlap session audit:

| Model (Session-Grouped 5-Fold CV) | Balanced Acc. | Macro F1 | ECE | Multiclass Brier | Leakage Gap |
|---|---:|---:|---:|---:|---:|
| **Perch 2.0 ONNX probe (1536-dim, 32 kHz)** | **0.865** | **0.865** | **0.093** | **0.227** | **−0.21 pp** |
| SmallCNN + time-roll | 0.650 | 0.635 | 0.050 | 0.422 | — |
| RandomForest baseline | 0.633 | 0.633 | 0.030 | 0.451 | +2.99 pp |
| SmallCNN PCEN | 0.615 | 0.609 | 0.074 | 0.494 | — |
| SmallCNN log-mel | 0.613 | 0.612 | 0.107 | 0.564 | — |
| OpenWhistle-Wav2Vec2 probe (16 kHz) | 0.535 | 0.535 | 0.315 | 0.767 | — |

Perch 2.0 ONNX outperforms the RandomForest baseline by +23.1 pp (exact two-sided McNemar $p = 6.84 \times 10^{-19}$, 139 vs. 28 discordant clips, 22.2 ms/clip CPU) and outperforms the speech-pretrained Wav2Vec2 probe (+33.0 pp), consistent with Nyquist physics (32 kHz / 16 kHz Nyquist preserves core bottlenose whistle contours vs. 8 kHz truncation). Reproducible materials shipped in the repository include a compact, SHA-256 verified OpenWhistle linear probe head (`38.5 KB`) for local inference, a real-audio 96 kHz field telemetry case study (`research/WILD_CASE_STUDY.md`), CLI batch and segment-slicing workflows (`batch_scan.py`, `extract_segments.py`, `export_onnx.py`), a zero-install interactive browser demo, 68 verified literature references, and 80 automated tests (75 Python + 5 TypeScript) enforcing acoustic-physics and statistical invariants in CI. External research-group adoption and downstream field deployment are ongoing prior to formal submission.

# AI usage disclosure

Generative AI coding and documentation assistance (Google Antigravity / Gemini models) was used during development for Python and TypeScript code scaffolding, frontend component implementation, unit-test generation, and drafting documentation and manuscript prose. The human author directed the system architecture, scientific problem framing, dataset selection, and evaluation protocols, verified all real-audio OpenWhistle and hydrophone runs, reviewed all code, tests, and bibliography records (`research/references.json`), and assumes full scientific responsibility for the software and manuscript.

# Acknowledgements

We acknowledge the creators of the OpenWhistle dataset [@openwhistle2026], the Watkins Marine Mammal Sound Database, Orcasound [@orcasound2024], MBARI MARS [@mbarimars2024], and the open-source Perch 2.0 ONNX community for making marine bioacoustic data and models openly accessible.

# References
