"""Real-dataset ingestion scaffolding (NOT executed by default).

Verified sources (see docs/FEASIBILITY_REPORT.md for provenance):
- Watkins Marine Mammal Sound Database (WHOI / New Bedford Whaling Museum):
  ~10,000 clips, >60 species, personal/academic use only, credit required.
  Hugging Face mirror: confit/wmms-parquet (32 species, 1.22 GB).
- NOAA / DOSITS educational resources: links in feasibility report.

Usage once you have legally obtained audio:
  python -m datasets.ingest --src /path/to/watkins_clips --manifest manifest.csv
Produces a session-grouped manifest CSV: path,label,session,species,location,sr
where `session` = recording session / original tape id so splits never leak.
"""
from __future__ import annotations
import argparse, csv, os


def build_manifest(src: str, out: str = "data/manifest.csv") -> int:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    rows = []
    for root, _, files in os.walk(src):
        for f in files:
            if f.lower().endswith((".wav", ".flac", ".mp3", ".aif", ".aiff")):
                rel = os.path.relpath(os.path.join(root, f), src)
                parts = rel.replace("\\", "/").split("/")
                label = parts[0] if len(parts) > 1 else "unknown"
                session = parts[1] if len(parts) > 2 else "unknown"
                rows.append({"path": os.path.join(root, f), "label": label,
                             "session": session, "species": label,
                             "location": "unknown", "sr": "unknown"})
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else
                           ["path", "label", "session", "species", "location", "sr"])
        w.writeheader(); w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--manifest", default="data/manifest.csv")
    a = ap.parse_args()
    print(f"Wrote {build_manifest(a.src, a.manifest)} rows -> {a.manifest}")
