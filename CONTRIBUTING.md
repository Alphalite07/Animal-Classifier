# Contributing to DELPHINUS

Thanks for helping improve reproducible dolphin bioacoustics. This is a
research workbench — correctness and honest metrics matter more than speed.

## Dev setup

```bash
git clone https://github.com/Alphalite07/Animal-Classifier.git
cd "Dolphin Classifier"
python -m venv .venv            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd web && npm ci && npm run build && cd ..
python run.py                   # http://localhost:8000
```

Requires Python 3.11+ and Node 20+. Optional research extras
(`transformers`, `pyarrow`, `pyyaml`) are imported lazily.

## Before you open a PR

```bash
python -m pytest -q                          # 49 tests, 0 skipped
cd web && npx tsc --noEmit && npm run build  # frontend must stay green
python scripts/sync_references.py --check    # registry/generated docs in sync
```

`git status` should be clean after a test run (runtime stores are gitignored).

## Scientific integrity rules (non-negotiable)

- **Never fabricate results.** Every number in `reports/`, the README, or the
  UI must come from a real run. Simulated presets are labelled as simulated.
- **References are verified or rejected.** Add citations only to
  `research/references.json` (canonical single source) with a checked
  DOI/arXiv/URL and a `used_in` field, then run
  `python scripts/sync_references.py` to regenerate the derived docs.
- **Leakage-proof evaluation stays mandatory** (session-grouped splits;
  see `evaluation/leakage.py` and Frey 2026 in the registry).
- Keep the 49-test suite green; add regression tests for bug fixes.
- Version bumps touch `api/main.py` (`VERSION`), `web/package.json`,
  `CITATION.cff`, and `.zenodo.json` together.
