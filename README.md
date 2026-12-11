# 🐬 Dolphin Acoustic Intelligence — Classification & Search Platform

Research-grade pipeline for dolphin vocalisation classification (whistle /
click / burst-pulse / ambient-unknown), acoustic similarity search, and
rigorous grouped evaluation — with an interactive Streamlit UI.

> **Important:** the bundled benchmark audio is **simulated** (synthetic,
> physiologically-inspired signals in `datasets/synthetic.py`, labelled as
> such throughout). It validates the full pipeline end-to-end. No dolphin
> accuracy is claimed. To produce scientific results, ingest licensed real
> recordings (Watkins Marine Mammal Sound Database / NOAA) with
> `datasets/ingest.py` and re-run training + evaluation. See
> [`docs/FEASIBILITY_REPORT.md`](docs/FEASIBILITY_REPORT.md) for verified
> dataset/model facts, licences, and the evaluation protocol.

## Quick start

```bash
pip install -r requirements.txt
python -m training.baseline_sklearn     # RandomForest baseline + report
python -m training.train_cnn --model small_cnn --epochs 25
python -m experiments.run_benchmark     # writes reports/BENCHMARK.md
streamlit run frontend/app.py
```

> Cloud note: files live in this cloud workspace, not on your computer.
> Run `freecode.sh/download` (or install Freecode) to work locally.
> Python 3.11/3.12 recommended for the full torch/torchaudio stack; the
> sklearn baseline + UI also run without torch (CNN loads only if present).

## What you get in the UI

- **Classify & Search** — pick an example clip or upload a WAV → log-mel
  spectrogram, top-k probabilities, abstention when confidence < 0.55,
  spectral stats, and the 10 most similar recordings with similarity scores
  and spectrogram thumbnails (filterable by class).
- **Model Comparison** — accuracy / macro-F1 / weighted-F1 / calibration /
  per-class F1 / FPR / bootstrap CIs for baseline vs. CNN.
- **Datasets & Models** — verified pretrained-model registry and dataset list.

## Layout

`preprocessing/` audio pipeline · `feature_extraction/` log-mel/MFCC/spectral ·
`models/` SmallCNN + CNN-Transformer + pretrained registry ·
`training/` grouped training (mixup, SpecAugment, focal/class-weighted,
early stopping) · `evaluation/` full metrics + CIs · `search_engine/`
FAISS/NumPy cosine index · `datasets/` synthetic generator + real-data
ingestion · `api/` FastAPI · `frontend/` Streamlit · `configs/` reproducible config.

## Scientific safeguards built in

- Splits grouped by recording session — no overlapping-segment leakage.
- `ambient_noise` = unknown/other class + confidence abstention.
- Every model compared against the RandomForest baseline; bootstrap CIs;
  calibration (ECE) reported, not just accuracy.
- Pretrained models used only as documented (none claims dolphin support —
  see `models/pretrained.py`); CLAP text search gated on validation.
- Seeds + config pinned in `configs/default.json`.
