# Research Gaps — This Project vs. Literature

| Gap | Literature requirement | Current state | Needed for |
|---|---|---|---|
| Real labelled recordings | Watkins/NOAA or P9-type corpora with provenance | Simulated only (`datasets/synthetic.py`) | Any dolphin performance claim |
| Call-type annotations on real data | Whistle contours / click trains / burst pulses annotated (P4 detectors) | Watkins labels are species-level | Whistle/click/burst task on real data |
| Sampling rate | ≥48 kHz clicks; ≥96–192 kHz species work (P9, P10) | 22.05 kHz default | Real click classification |
| Event-level aggregation | BANTER two-stage design (P4) | Clip-level only | Species identification |
| Detector front-end | PAMGuard-style detection/segmentation (P4) | Pre-segmented 2 s clips | Continuous PAM recordings |
| PCEN validation | Cross-site testing (P6) | Synthetic ablation negative (D2) | Default representation change |
| Calibration/uncertainty | ECE + abstention operating points reported | Implemented (ECE, 0.55 abstention) | Real-data validation |
| Expert validation | Human-verified labels, inter-annotator agreement | Absent | Scientific-grade claims |
