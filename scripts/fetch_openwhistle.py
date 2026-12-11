"""Fetch a compact real OpenWhistle subset from Hugging Face (no torchcodec).

Downloads parquet shards of dolphinteam/OpenWhistle-CNN config
'review-sample' (revision 49242e751ac57b2cc7b8131a86fd9c1497cfcddb) via the
Hub API, decodes embedded WAV bytes with soundfile, and writes clips +
a provenance manifest. Columns: audio{bytes,path}, spectrogram, label,
file_name, recording (session), onset, offset.

Run: python scripts/fetch_openwhistle.py   (from anywhere)
"""
from __future__ import annotations
import csv, hashlib, io, os
import numpy as np
import soundfile as sf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_WAV = os.path.join(REPO, "data", "real_clips")
OUT_CSV = os.path.join(REPO, "data", "manifests", "real_benchmark_manifest.csv")
REPO_ID = "dolphinteam/OpenWhistle-CNN"
REVISION = "49242e751ac57b2cc7b8131a86fd9c1497cfcddb"
CONFIG = "review-sample"
MAX_PER_LABEL = 300


def main():
    import pyarrow.parquet as pq
    import requests
    files = [f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/review-sample/{s}"
             for s in ("train-00000-of-00001.parquet", "test-00000-of-00001.parquet")]
    print("parquet shards:", files)
    os.makedirs(OUT_WAV, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    rows, counts = [], {}
    for url in files:
        data = requests.get(url, timeout=300).content
        table = pq.read_table(io.BytesIO(data))
        cols = {n: table.column(n).to_pylist() for n in table.column_names}
        print("rows in shard:", table.num_rows, "cols:", table.column_names)
        for i in range(table.num_rows):
            lab = str(cols["label"][i])
            if counts.get(lab, 0) >= MAX_PER_LABEL:
                continue
            audio = cols["audio"][i]
            raw = audio.get("bytes") if isinstance(audio, dict) else None
            if raw is None:
                continue
            arr, sr = sf.read(io.BytesIO(raw))
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim > 1: arr = arr.mean(1)
            counts[lab] = counts.get(lab, 0) + 1
            session = str(cols.get("recording", ["unknown"] * table.num_rows)[i])
            fname = f"{lab}_{len(rows):05d}.wav".replace("/", "_").replace(" ", "_")
            path = os.path.join(OUT_WAV, fname)
            sf.write(path, arr, int(sr))
            h = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
            m = hashlib.md5(arr.tobytes()).hexdigest()
            rows.append({"path": path, "label": lab, "session_id": session,
                         "native_sr": int(sr), "nyquist_hz": int(sr) // 2,
                         "duration_sec": round(len(arr) / int(sr), 3),
                         "sha256_16": h, "md5_audio": m,
                         "onset_sec": cols.get("onset", [""] * table.num_rows)[i],
                         "offset_sec": cols.get("offset", [""] * table.num_rows)[i],
                         "dataset": "dolphinteam/OpenWhistle-CNN (review-sample)",
                         "license_credit": "OpenWhistle / dolphinteam (see HF card)"})
    fields = list(rows[0].keys()) if rows else ["path"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print("rows:", len(rows), "counts:", counts)
    print("sessions:", len({r['session_id'] for r in rows}))
    print("manifest:", OUT_CSV)


if __name__ == "__main__":
    main()
