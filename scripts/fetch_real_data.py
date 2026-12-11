"""Reproducible real-data ingestion (Phase 2).

Sources (verified; see research/DATASET_REVIEW.md):
- Watkins Marine Mammal Sound Database (Sayigh et al. 2016,
  doi:10.1121/2.0000358): academic/personal use, credit required,
  commercial prohibited. Obtained via the public Internet Archive mirror
  referenced by Frey (2026, doi:10.32942/x2p68x) or HF `confit/wmms-parquet`.
  File names encode year+tape (first 5 chars) = session/tape grouping key.
- OpenWhistle (Mustun et al. 2026, arXiv:2609.34839):
  HF collection dolphinteam/neurips26-openwhistle.
- DCLDE 2022 Oahu / HICEAS (doi:10.25921/e12p-gj65): ~4 TB FLAC on Google
  Cloud Public Datasets — too large for this environment; adapter only.

This script NEVER downloads restricted audio automatically. It:
1. Scans a local directory (already legally obtained) of .wav clips.
2. Reads native sample rate via soundfile (logs Nyquist truncation when a
   target SR < native would discard energy).
3. Derives session_id from Watkins-style filenames when present
   (species + first 5 chars = YYTTT tape code), else from parent folders.
4. Computes an MD5 audio-content hash for near-duplicate/leakage auditing.
5. Writes a provenance manifest CSV (session_id, tape_id, species,
   call_type if inferable from path tokens, native_sr, nyquist_hz, md5).

Usage:
  python scripts/fetch_real_data.py --src /path/to/clips --out data/manifest.csv
  python scripts/fetch_real_data.py --src /path/to/clips --out data/manifest.csv \
      --target-sr 22050   # logs nyquist_truncated=True where native SR exceeds target
"""
from __future__ import annotations
import argparse, csv, hashlib, os, re
import soundfile as sf

CALL_TOKENS = {"whistle": "whistle", "click": "click", "burst": "burst_pulse",
               "pulse": "burst_pulse", "ambient": "ambient_noise", "noise": "ambient_noise"}


def md5_of_file(path: str, buf=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def session_from_name(rel: str) -> tuple[str, str]:
    """Watkins filenames begin YYTTT (year+tape). Return (session, tape)."""
    base = os.path.basename(rel)
    m = re.match(r"^(\d{2}\d{3})", base)
    if m:
        tape = m.group(1)
        parts = rel.replace("\\", "/").split("/")
        species = parts[0] if len(parts) > 1 else "unknown"
        return f"{species}/{tape}", tape
    parts = rel.replace("\\", "/").split("/")
    species = parts[0] if len(parts) > 1 else "unknown"
    session = "/".join(parts[:2]) if len(parts) > 2 else "unknown"
    return session, ""


def call_type_from_path(rel: str) -> str:
    low = rel.lower()
    for tok, lab in CALL_TOKENS.items():
        if tok in low:
            return lab
    return "unknown"


def build_manifest(src: str, out: str, target_sr: int | None = None) -> dict:
    rows = []
    for root, _, files in os.walk(src):
        for f in sorted(files):
            if not f.lower().endswith((".wav", ".flac")):
                continue
            p = os.path.join(root, f)
            rel = os.path.relpath(p, src)
            info = sf.info(p)
            session, tape = session_from_name(rel)
            parts = rel.replace("\\", "/").split("/")
            truncated = bool(target_sr and info.samplerate > target_sr)
            rows.append({
                "path": p, "species": parts[0] if len(parts) > 1 else "unknown",
                "session_id": session, "tape_id": tape,
                "recording_date": tape[:2] if tape else "",
                "call_type": call_type_from_path(rel),
                "native_sr": info.samplerate, "nyquist_hz": info.samplerate // 2,
                "duration_sec": round(info.duration, 3), "channels": info.channels,
                "target_sr": target_sr or "", "nyquist_truncated": truncated,
                "md5": md5_of_file(p), "provenance": "local legally-obtained clips",
            })
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fields = list(rows[0].keys()) if rows else ["path"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    return {"n": len(rows), "sessions": len({r["session_id"] for r in rows}),
            "truncated": sum(r["nyquist_truncated"] for r in rows),
            "out": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/manifest.csv")
    ap.add_argument("--target-sr", type=int, default=None,
                    help="If set, flags files whose native SR exceeds it (Nyquist truncation).")
    a = ap.parse_args()
    print(build_manifest(a.src, a.out, a.target_sr))
