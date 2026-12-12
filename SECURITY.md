# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 1.1.x | ✅ security fixes |
| < 1.1.0 | ❌ please upgrade |

## Threat model: local vs public deployment

DELPHINUS has two clearly separated modes:

- **Local (default).** `open-local` lets the operator open files already on
  this machine by path (zero-copy, multi-GB safe). This is a deliberate
  local-workstation feature — the server never deletes user files. **Never
  expose a default-mode instance to an untrusted network.**
- **Public demo** (`DELPHINUS_PUBLIC_DEMO=1`). Hardened for hosted use:
  `open-local` returns `403`, uploads are extension-allowlisted (`.wav`/
  `.flac`) and size-capped (`413` beyond
  `DELPHINUS_PUBLIC_UPLOAD_MAX_BYTES`, default 64 MB), CORS allows no
  cross-origin credentialed calls, and malformed spans/speeds/bandpass
  ranges return clean `400` JSON. Uploads live in `data/uploads/` and are
  TTL-swept after 24 h; use ephemeral storage and a reverse proxy with its
  own request limits in production (see `docs/DEPLOYMENT.md`).

## Reporting a vulnerability

Please report privately — do **not** open a public issue for security bugs.

- Use GitHub's *Report a vulnerability* flow on this repository
  (**Security → Advisories → New draft security advisory**), or
- email the maintainer via the address in `CITATION.cff`.

Include: affected version/commit, endpoint or component, reproduction steps,
and impact. We aim to acknowledge within a few days and ship a fix on the
1.1.x line with regression tests.
