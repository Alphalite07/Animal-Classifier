# Deployment — GitHub Pages Live Demo, Public Demo & Hugging Face Spaces

## GitHub Pages Interactive Live Demo (2-Click Enable)

The repository ships a unified dual-target React build (`npm run build:pages`,
`VITE_DEMO_MODE=static`) and automated workflow (`.github/workflows/pages.yml`)
that deploys a 100% client-side interactive bioacoustics demo to:

`https://alphalite07.github.io/Animal-Classifier/`

### Enable in 2 Clicks
1. Open **Repository Settings → Pages**.
2. Under **Build and deployment → Source**, select **GitHub Actions**.

Every push to `main` (or manual **Run workflow** in Actions) automatically runs
`python scripts/sync_demo_data.py` → `cd web && npm ci && npm run build:pages`
and publishes `web/dist-pages/`. All 9 verified JSON benchmark reports, all
53 citations (`references.json` + `references.bib`) -> updated to **68 verified citations** in `v2.0.0`, and the 7-basin cetacean
registry are synced automatically with zero drift.

## Public-demo mode (recommended for any hosted FastAPI deployment)

```bash
DELPHINUS_PUBLIC_DEMO=1 python run.py --host 0.0.0.0 --port 8000
```

In this mode `/api/audio/open-local` returns **403** (arbitrary local-path
access is disabled), uploads are capped (`DELPHINUS_PUBLIC_UPLOAD_MAX_BYTES`,
default 64 MB), and `/api/audio/{id}/segments.zip` is capped to 25 clips / 15 s
each. `GET /api/health` reports `public_demo: true`, `open_local_allowed: false`,
and the active inference runtime (`onnx-cpu` / `torch-cpu` / `sklearn`).

## Hugging Face Spaces (Docker)

1. Create a Space with the **Docker** SDK.
2. Use the repo `Dockerfile` (multi-stage: builds `web/dist`, then serves
   API + UI on port 8000).
3. Set the Space environment variable `DELPHINUS_PUBLIC_DEMO=1`.
4. The app serves the React workbench at `/` and the API under `/api/*`.
   Verify with `GET /api/health` → `public_demo: true`, and confirm
   open-local is blocked (403) before announcing the Space.

## Zenodo (archival DOI)

`.zenodo.json` at the repo root makes GitHub releases minted from this
repository automatically request a Zenodo DOI on publish (once the
GitHub↔Zenodo integration is enabled for the repo). The software citation
itself lives in `CITATION.cff`; the scientific bibliography is the verified
53-reference registry in `research/references.json` (BibTeX:
`research/references.bib`).
