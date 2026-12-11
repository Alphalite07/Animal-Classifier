# Reproducibility

## Environment
Python 3.11–3.14 tested (3.14.8 used for generated artifacts).
`pip install -r requirements.txt` (torch optional for sklearn-only paths).

## Commands (in order)
```bash
pip install -r requirements.txt
python -m pytest tests/ -q                                  # 11 tests
python -m training.baseline_sklearn                         # RF report (simulated)
python -m training.train_cnn --model small_cnn --epochs 25  # CNN (simulated)
python -m experiments.run_benchmark                         # reports/BENCHMARK.md
python scripts/make_results_table.py                        # research/RESULTS_TABLE.md/.tex
cd web && npm ci && npm run build && cd ..                 # React UI bundle -> web/dist
python run.py                                               # UI + API on :8000 (or uvicorn api.main:app --port 8000)
python scripts/visual_qa.py                                 # Playwright screenshots (needs server + chromium)
```

## Leakage diagnostic (simulated)
```bash
python -c "from evaluation.leakage import leakage_diagnostic; ..."  # see EXPERIMENTS.md
```
Grouped vs random CV gap reported in `reports/leakage_diagnostic_simulated.json`.

## Real data
```bash
python scripts/fetch_real_data.py --src /path/to/clips --out data/manifest.csv --target-sr 22050
```
Then retrain on the manifest with grouped folds; simulated reports remain
separate. Seeds: 42 everywhere (`configs/default.json`).

## Foundation models
Perch 2.0 / SurfPerch / AVES / NatureLM-audio are documented candidates
(research/) but NOT wired in: Perch needs TensorFlow+Hoplite (unavailable/
heavy here); OpenWhistle provides `dolphinteam/OpenWhistle-Wav2Vec2.0` via
HF for future probing. No pretrained dolphin claim is made.
