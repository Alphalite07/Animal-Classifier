"""Crash-resumable batch scanner (DELPHINUS v1.2.0).

Scans a folder tree of recordings with ONNX / PyTorch / Starter RF runtime,
appending one JSONL line per file to an output file. Re-running skips files
already recorded (by absolute path + size + mtime), so a crash/OOM/killed run
resumes where it left off — never re-scanning finished files, never losing
completed rows. Each line is flushed + fsync'd before moving on.

Usage:
  python scripts/batch_scan.py path/to/audio_dir --out scans.jsonl \
      [--threshold 0.55] [--runtime auto|onnx|torch] \
      [--basin north_atlantic | --lat 36.0 --lon -122.0] [--month 7]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _done_keys(out_path: str) -> set[str]:
    keys = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    if r.get("key"):
                        keys.add(r["key"])
                except Exception:
                    continue
    return keys


def _file_key(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}"


def load_classifier(runtime: str = "auto", onnx_path: str | None = None) -> tuple[Any, str]:
    """Select inference runtime: auto prefers ONNX when a checkpoint exists."""
    from models.onnx_runtime import OnnxAcousticClassifier, find_default_onnx, onnx_available

    if runtime == "onnx":
        path = onnx_path or find_default_onnx()
        if not onnx_available():
            raise RuntimeError("onnxruntime is not installed — cannot use --runtime onnx")
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(
                f"No ONNX model found ({path or 'checkpoints/small_cnn.onnx'}). "
                "Run: python scripts/export_onnx.py"
            )
        return OnnxAcousticClassifier(path), "onnx-cpu"

    if runtime == "auto":
        path = onnx_path or find_default_onnx()
        if onnx_available() and path and os.path.isfile(path):
            return OnnxAcousticClassifier(path), "onnx-cpu"

    from models.beginner_model import SimpleDolphinClassifier

    clf = SimpleDolphinClassifier()
    clf.fit_builtin_samples()
    return clf, "sklearn"


def scan_file(
    clf: Any,
    path: str,
    threshold: float = 0.55,
    *,
    runtime_name: str = "sklearn",
    basin_filter: Any = None,
    basin_kwargs: dict[str, Any] | None = None,
) -> dict:
    """One file -> result row (events + health). Never raises on bad audio."""
    import soundfile as sf
    from preprocessing.audio_health import analyze_audio_health, remove_dc

    info = sf.info(path)
    sr = info.samplerate
    events = clf.predict_file(path, threshold=threshold)

    basin_meta = None
    if basin_filter is not None and basin_kwargs:
        priors = basin_filter.species_priors(**basin_kwargs)
        basin_meta = {
            "basin_id": priors["basin_id"],
            "basin_name": priors["basin_name"],
            "month": priors["month"],
            "mode": priors["mode"],
            "expected_species_count": len(priors["expected_species"]),
        }
        for ev in events:
            raw_probs = ev.get("probs") or {ev["label"]: float(ev.get("confidence", 0.0))}
            filt = basin_filter.filter_probabilities(raw_probs, **basin_kwargs)
            ev["raw_probs"] = filt["raw_probs"]
            ev["filtered_probs"] = filt["filtered_probs"]
            ev["basin_id"] = filt["basin_id"]

    # bounded health sample: first 30 s (health of a long file is span-representative)
    with sf.SoundFile(path) as f:
        n = min(info.frames, int(30 * sr))
        head = f.read(n, always_2d=False)
    if head.ndim > 1:
        head = head.mean(1)
    health = analyze_audio_health(remove_dc(np.asarray(head, dtype=np.float32)), sr)
    row: dict[str, Any] = {
        "path": os.path.abspath(path),
        "format": info.format,
        "sample_rate": int(sr),
        "channels": int(info.channels),
        "duration_s": round(info.frames / sr, 3),
        "runtime": runtime_name,
        "n_events": len(events),
        "events": events,
        "health": health,
        "key": _file_key(path),
        "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if basin_meta is not None:
        row["basin"] = basin_meta
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DELPHINUS crash-resumable batch scanner")
    ap.add_argument("root", help="folder of .wav/.flac recordings (recursive)")
    ap.add_argument("--out", default="batch_scan_results.jsonl", help="JSONL output (resumable)")
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--limit", type=int, default=None, help="stop after N new files (tests)")
    ap.add_argument("--runtime", choices=["auto", "onnx", "torch"], default="auto",
                    help="Inference runtime (auto prefers ONNX when available)")
    ap.add_argument("--onnx-path", default=None, help="Optional explicit path to .onnx model")
    ap.add_argument("--basin", default=None, help="Ocean basin ID for geographic prior filtering")
    ap.add_argument("--lat", type=float, default=None, help="Latitude (-90..90) for basin lookup")
    ap.add_argument("--lon", type=float, default=None, help="Longitude (-180..180) for basin lookup")
    ap.add_argument("--month", type=int, default=None, help="Calendar month (1-12) for seasonal priors")
    ap.add_argument("--basin-mode", choices=["soft", "hard"], default="soft", help="Prior weighting mode")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.root):
        print(f"error: not a folder: {args.root}", file=sys.stderr)
        return 2

    basin_filter = None
    basin_kwargs: dict[str, Any] | None = None
    if args.basin or (args.lat is not None and args.lon is not None):
        from evaluation.ocean_filter import OceanBasinFilter

        basin_filter = OceanBasinFilter()
        basin_kwargs = {
            "basin": args.basin,
            "lat": args.lat,
            "lon": args.lon,
            "month": args.month,
            "mode": args.basin_mode,
        }
        try:
            basin_filter.species_priors(**basin_kwargs)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    try:
        clf, runtime_name = load_classifier(args.runtime, args.onnx_path)
    except Exception as e:
        print(f"error: failed to initialize runtime {args.runtime!r}: {e}", file=sys.stderr)
        return 2

    done = _done_keys(args.out)
    files = []
    for dirpath, _dirs, names in os.walk(args.root):
        for n in sorted(names):
            if n.lower().endswith((".wav", ".flac")):
                files.append(os.path.join(dirpath, n))
    print(f"found {len(files)} audio files; {len(done)} already done — resuming (runtime={runtime_name})")
    fh = open(args.out, "a", encoding="utf-8")
    n_new = n_skip = n_err = 0
    try:
        for path in files:
            key = _file_key(path)
            if key in done:
                n_skip += 1
                continue
            try:
                row = scan_file(
                    clf,
                    path,
                    args.threshold,
                    runtime_name=runtime_name,
                    basin_filter=basin_filter,
                    basin_kwargs=basin_kwargs,
                )
            except Exception as e:
                row = {
                    "path": os.path.abspath(path),
                    "key": key,
                    "runtime": runtime_name,
                    "error": str(e),
                    "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                n_err += 1
            fh.write(json.dumps(row, default=float) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            done.add(key)
            n_new += 1
            print(f"  [{n_new}] {os.path.basename(path)} events={row.get('n_events', 'ERR')}")
            if args.limit and n_new >= args.limit:
                break
    finally:
        fh.close()
    print(f"done: {n_new} scanned, {n_skip} skipped (already in {args.out}), {n_err} errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
