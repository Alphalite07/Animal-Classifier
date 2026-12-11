# Reproducibility

## Environment
Python 3.11–3.14 tested (3.14.8 used for generated artifacts); Node 20+ for the React app in `web/`.
`pip install -r requirements.txt` (torch optional for sklearn-only paths).

## Web app
`python run.py` serves the FastAPI backend (`api/main.py`) and the compiled
React bundle (`web/dist`) together at http://localhost:8000 — one process, no
CORS. Beginners open in **Simple** mode; the **Research** toggle reveals DSP,
Grad-CAM, exact telemetry, and Raven Pro export. `SimpleDolphinClassifier`
(`models/beginner_model.py`) is the 10-line Python front door — see
`GETTING_STARTED.md`.

## Commands (in order)
```bash
pip install -r requirements.txt
python -m pytest tests/ -q                                  # 24 tests (incl. streaming API + beginner model)
python -m training.baseline_sklearn                         # RF report (simulated)
python -m training.train_cnn --model small_cnn --epochs 25  # CNN (simulated)
python -m experiments.run_benchmark                         # reports/BENCHMARK.md
python scripts/make_results_table.py                        # research/RESULTS_TABLE.md/.tex
cd web && npm ci && npm run build && cd ..                 # React UI bundle -> web/dist
python run.py                                               # app at http://localhost:8000 (Simple mode; Research toggle in-app)
python scripts/visual_qa.py                                 # Playwright screenshots of the React app (needs server + chromium)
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
