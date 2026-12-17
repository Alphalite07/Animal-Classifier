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
python -m pytest tests/ -q                                  # full test suite (0 failed, 0 skipped)
python scripts/export_onnx.py --quantize int8 --benchmark reports/onnx_benchmark.json
python scripts/benchmark_perch.py                           # real OpenWhistle Perch 2.0 ONNX 5-fold grouped CV
python scripts/sync_demo_data.py                            # sync verified JSONs to web/public/demo-data/
python scripts/make_results_table.py                        # research/RESULTS_TABLE.md/.tex
cd web && npm ci && npm run build && npm run build:pages && cd ..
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

## Foundation models (v1.2.0)
- **Google Perch 2.0 ONNX (`models/perch_onnx.py` + `scripts/benchmark_perch.py`)**:
  uses the Apache-2.0 ONNX release `justinchuby/Perch-onnx` (`perch_v2_no_dft.onnx`,
  5 s @ 32 kHz, 1536-dim embeddings, lazy-cached in `~/.cache/delphinus/models/`).
  Real OpenWhistle 5-fold session-grouped CV (480 clips / 189 sessions):
  **0.865** balanced accuracy, **0.865** macro-F1, **0.093** ECE, **0.227** multiclass Brier,
  **−0.21 pp** leakage gap, McNemar **p = 6.84×10⁻¹⁹** vs RF (`reports/perch_benchmark.json`).
- **OpenWhistle-Wav2Vec2 (`scripts/foundation_benchmark.py`)**: 0.535 balanced accuracy
  (negative result vs RF `0.633`, McNemar p = 0.0022; `reports/foundation_benchmark.json`).
- **Google Multispecies Whale (`models/multispecies.py`)**: optional adapter when local
  `google/multispecies-whale` ONNX weights are supplied via `DELPHINUS_WHALE_MODEL_PATH`.
