# Deployment — public demo & Hugging Face Spaces

## Public-demo mode (recommended for any hosted deployment)

```bash
DELPHINUS_PUBLIC_DEMO=1 python run.py --host 0.0.0.0 --port 8000
```

In this mode `/api/audio/open-local` returns **403** (arbitrary local-path
access is disabled) and upload-based analysis remains fully available.
`GET /api/health` reports `public_demo: true` and
`open_local_allowed: false`. For a locked-down local install without the
demo banner semantics, set `DELPHINUS_ALLOW_OPEN_LOCAL=0`.

Existing protections still apply: uploads stream to disk (never fully in
RAM), temp uploads are TTL-swept after 24 h, corrupt files return clean
JSON errors, and user-owned local files are never deleted.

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
49-reference registry in `research/references.json` (BibTeX:
`research/references.bib`).
