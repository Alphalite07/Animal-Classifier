"""Bulk Segment Slicer (DELPHINUS v1.2.0 — BirdNET segments.py equivalent).

Low-RAM, streaming bulk clip extractor for large passive acoustic monitoring
(PAM) deployments. Reads detection tables from `batch_scan.py` (.jsonl), CSV
(.csv), or Cornell Raven Pro selection tables (.txt/.tsv), seeks directly into
multi-gigabyte WAV/FLAC files via `soundfile.SoundFile.seek` + `read`, and
writes confidence-prefixed clips organized by class plus a master manifest.

Usage:
  python scripts/extract_segments.py \
      --detections scans.jsonl \
      --audio-dir path/to/audio \
      --out extracted_segments \
      [--min-conf 0.60] [--pad 0.5] [--max-per-class 200] \
      [--sort confidence|time] [--verified-only] \
      [--bandpass 2000,24000] [--time-expand 1.0]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
MANIFEST_FIELDS = [
    "output_file",
    "source_file",
    "label",
    "start_s",
    "end_s",
    "padded_start_s",
    "padded_end_s",
    "duration_s",
    "confidence",
    "snr_db",
    "sample_rate",
    "md5",
]


def sanitize_token(text: str, fallback: str = "unknown") -> str:
    """Return a filesystem- and zip-safe filename token (no path separators or '..')."""
    s = str(text or "").strip().replace("\\", "_").replace("/", "_")
    s = _SAFE_RE.sub("_", s).strip("._-")
    while ".." in s:
        s = s.replace("..", "_")
    return s[:80] or fallback


def _parse_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _is_verified(row: dict[str, Any]) -> bool:
    verdict = str(row.get("verdict") or row.get("Verdict") or "").strip().lower()
    if verdict == "confirmed":
        return True
    v = row.get("verified")
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("1", "true", "yes", "confirmed"):
        return True
    return False


def _resolve_audio_path(raw_path: str | None, audio_dir: str, fallback_audio: str | None = None) -> str | None:
    """Resolve a detection's source audio path safely without path traversal."""
    if raw_path:
        raw_path = str(raw_path).strip()
        if os.path.isabs(raw_path) and os.path.isfile(raw_path):
            return os.path.abspath(raw_path)
        if audio_dir:
            base = os.path.abspath(audio_dir)
            # Check direct relative join (contained inside audio_dir)
            cand = os.path.abspath(os.path.join(base, raw_path))
            if os.path.commonpath([base, cand]) == base and os.path.isfile(cand):
                return cand
            # Fallback: basename match inside audio_dir (recursive walk cache avoided by direct check first)
            bn = os.path.basename(raw_path)
            cand2 = os.path.abspath(os.path.join(base, bn))
            if os.path.commonpath([base, cand2]) == base and os.path.isfile(cand2):
                return cand2
            for dirpath, _dirs, names in os.walk(base):
                if bn in names:
                    return os.path.abspath(os.path.join(dirpath, bn))
    if fallback_audio and os.path.isfile(fallback_audio):
        return os.path.abspath(fallback_audio)
    return None


def _find_single_audio(audio_dir: str) -> str | None:
    if not audio_dir:
        return None
    if os.path.isfile(audio_dir):
        return os.path.abspath(audio_dir)
    if not os.path.isdir(audio_dir):
        return None
    found: list[str] = []
    for dirpath, _dirs, names in os.walk(audio_dir):
        for n in sorted(names):
            if n.lower().endswith((".wav", ".flac")):
                found.append(os.path.join(dirpath, n))
                if len(found) > 1:
                    return found[0]
    return found[0] if found else None


def load_detections(det_path: str, audio_dir: str = "") -> list[dict[str, Any]]:
    """Parse detections from .jsonl (batch_scan), .csv, or Raven Pro .txt/.tsv."""
    ext = os.path.splitext(det_path)[1].lower()
    fallback_audio = _find_single_audio(audio_dir)
    out: list[dict[str, Any]] = []

    if ext == ".jsonl":
        with open(det_path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"[warn] skipping malformed JSONL line {lineno}: {e}", file=sys.stderr)
                    continue
                if "events" in rec and isinstance(rec["events"], list):
                    src = rec.get("path") or rec.get("source_file") or ""
                    for ev in rec["events"]:
                        if not isinstance(ev, dict):
                            continue
                        conf = ev.get("confidence")
                        if conf is None and ev.get("confidence_pct") is not None:
                            conf = _parse_float(ev.get("confidence_pct")) / 100.0
                        out.append({
                            "source_raw": ev.get("path") or src,
                            "source_file": _resolve_audio_path(ev.get("path") or src, audio_dir, fallback_audio),
                            "start_s": _parse_float(ev.get("start_s", ev.get("begin_s", 0.0))),
                            "end_s": _parse_float(ev.get("end_s", 0.0)),
                            "label": str(ev.get("label") or ev.get("what") or "unknown"),
                            "confidence": _parse_float(conf, 0.0),
                            "verified": _is_verified(ev) or _is_verified(rec),
                        })
                elif "start_s" in rec or "begin_s" in rec:
                    src = rec.get("path") or rec.get("source_file") or ""
                    out.append({
                        "source_raw": src,
                        "source_file": _resolve_audio_path(src, audio_dir, fallback_audio),
                        "start_s": _parse_float(rec.get("start_s", rec.get("begin_s", 0.0))),
                        "end_s": _parse_float(rec.get("end_s", 0.0)),
                        "label": str(rec.get("label") or rec.get("what") or "unknown"),
                        "confidence": _parse_float(rec.get("confidence", 0.0)),
                        "verified": _is_verified(rec),
                    })
        return out

    # CSV or Raven Pro TSV (.txt / .tsv)
    delimiter = "\t" if ext in (".txt", ".tsv") else ","
    with open(det_path, encoding="utf-8", newline="") as fh:
        sample = fh.read(2048)
        fh.seek(0)
        if ext not in (".txt", ".tsv") and "\t" in sample and "," not in sample.splitlines()[0]:
            delimiter = "\t"
        reader = csv.DictReader(fh, delimiter=delimiter)
        for row in reader:
            if not row:
                continue
            start_s = _parse_float(
                row.get("Begin Time (s)")
                or row.get("start_s")
                or row.get("begin_s")
                or row.get("Start (s)"),
                -1.0,
            )
            end_s = _parse_float(
                row.get("End Time (s)")
                or row.get("end_s")
                or row.get("End (s)"),
                -1.0,
            )
            if start_s < 0 or end_s <= start_s:
                continue
            src = (
                row.get("Begin File")
                or row.get("Source File")
                or row.get("source_file")
                or row.get("path")
                or row.get("file")
                or ""
            )
            label = (
                row.get("Label")
                or row.get("Species")
                or row.get("label")
                or row.get("Annotation")
                or "unknown"
            )
            conf = _parse_float(
                row.get("Confidence")
                or row.get("confidence")
                or row.get("Score")
                or row.get("peak_conf"),
                1.0,
            )
            out.append({
                "source_raw": src,
                "source_file": _resolve_audio_path(src, audio_dir, fallback_audio),
                "start_s": start_s,
                "end_s": end_s,
                "label": str(label).strip() or "unknown",
                "confidence": conf,
                "verified": _is_verified(row),
            })
    return out


def _read_segment_streaming(
    path: str,
    start_s: float,
    end_s: float,
    pad_s: float = 0.5,
    bandpass_hz: tuple[float, float] | None = None,
    time_expand: float = 1.0,
) -> tuple[np.ndarray, int, float, float]:
    """Stream exact padded window from disk via seek+read without loading full file."""
    with sf.SoundFile(path) as f:
        sr = int(f.samplerate)
        total_frames = int(f.frames)
        dur = total_frames / sr if sr > 0 else 0.0
        p_start = max(0.0, start_s - pad_s)
        p_end = min(dur, end_s + pad_s)
        s0 = max(0, int(round(p_start * sr)))
        s1 = min(total_frames, int(round(p_end * sr)))
        if s1 <= s0:
            return np.zeros(0, dtype=np.float32), sr, p_start, p_end
        f.seek(s0)
        y = f.read(s1 - s0, dtype="float32", always_2d=False)

    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.where(np.isfinite(y), y, 0.0)
    y = np.clip(y, -1.0, 1.0).astype(np.float32)

    if bandpass_hz is not None:
        from preprocessing.dsp import bandpass
        y = bandpass(y, sr, bandpass_hz[0], bandpass_hz[1])

    if time_expand != 1.0 and len(y) > 0:
        from scipy.signal import resample as fr
        n_out = max(1, int(round(len(y) * time_expand)))
        y = fr(y, n_out).astype(np.float32)
        y = np.clip(y, -1.0, 1.0)

    return y, sr, round(p_start, 3), round(p_end, 3)


def _encode_wav_and_md5(y: np.ndarray, sr: int) -> tuple[bytes, str]:
    buf = io.BytesIO()
    sf.write(buf, y, int(sr), format="WAV", subtype="PCM_16")
    raw = buf.getvalue()
    return raw, hashlib.md5(raw).hexdigest()


def extract_segments(
    detections_path: str,
    audio_dir: str,
    out_dir: str,
    *,
    min_conf: float = 0.60,
    pad: float = 0.5,
    max_per_class: int = 200,
    sort_by: str = "confidence",
    verified_only: bool = False,
    bandpass_hz: tuple[float, float] | None = None,
    time_expand: float = 1.0,
) -> dict[str, Any]:
    """Run bulk segment extraction and return summary stats."""
    from preprocessing.audio_health import analyze_audio_health

    dets = load_detections(detections_path, audio_dir)
    filtered = [
        d for d in dets
        if d["confidence"] >= min_conf
        and d["end_s"] > d["start_s"]
        and (not verified_only or d["verified"])
    ]

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in filtered:
        by_class[d["label"]].append(d)

    selected: list[dict[str, Any]] = []
    for label, rows in sorted(by_class.items()):
        if sort_by == "time":
            rows.sort(key=lambda r: (r.get("source_file") or "", r["start_s"], -r["confidence"]))
        else:
            rows.sort(key=lambda r: (-r["confidence"], r.get("source_file") or "", r["start_s"]))
        selected.extend(rows[:max_per_class] if max_per_class > 0 else rows)

    os.makedirs(out_dir, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    used_paths: set[str] = set()
    n_extracted = 0
    n_skipped = 0

    for d in selected:
        src = d.get("source_file")
        if not src or not os.path.isfile(src):
            print(f"[warn] missing source audio for detection ({d.get('source_raw')!r}) — skipping", file=sys.stderr)
            n_skipped += 1
            continue
        try:
            y, sr, p_start, p_end = _read_segment_streaming(
                src,
                d["start_s"],
                d["end_s"],
                pad_s=pad,
                bandpass_hz=bandpass_hz,
                time_expand=time_expand,
            )
            if len(y) == 0:
                n_skipped += 1
                continue
        except Exception as e:
            print(f"[warn] corrupt or unreadable audio {src!r}: {e} — skipping", file=sys.stderr)
            n_skipped += 1
            continue

        safe_label = sanitize_token(d["label"], "unknown")
        safe_stem = sanitize_token(os.path.splitext(os.path.basename(src))[0], "audio")
        class_dir = os.path.join(out_dir, safe_label)
        os.makedirs(class_dir, exist_ok=True)

        base_name = f"{d['confidence']:.3f}_{safe_stem}_{d['start_s']:.1f}s"
        rel_path = os.path.join(safe_label, f"{base_name}.wav")
        idx = 1
        while rel_path in used_paths or os.path.exists(os.path.join(out_dir, rel_path)):
            rel_path = os.path.join(safe_label, f"{base_name}_{idx}.wav")
            idx += 1
        used_paths.add(rel_path)

        wav_bytes, md5 = _encode_wav_and_md5(y, sr)
        out_path = os.path.join(out_dir, rel_path)
        with open(out_path, "wb") as out_fh:
            out_fh.write(wav_bytes)

        snr_db = analyze_audio_health(y, sr)["snr_db"]
        manifest_rows.append({
            "output_file": rel_path.replace("\\", "/"),
            "source_file": os.path.abspath(src),
            "label": d["label"],
            "start_s": round(d["start_s"], 3),
            "end_s": round(d["end_s"], 3),
            "padded_start_s": p_start,
            "padded_end_s": p_end,
            "duration_s": round(len(y) / sr, 3),
            "confidence": round(d["confidence"], 4),
            "snr_db": round(float(snr_db), 2),
            "sample_rate": int(sr),
            "md5": md5,
        })
        n_extracted += 1

    manifest_path = os.path.join(out_dir, "segments_manifest.csv")
    with open(manifest_path, "w", encoding="utf-8", newline="") as mfh:
        writer = csv.DictWriter(mfh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    return {
        "total_detections": len(dets),
        "filtered_detections": len(filtered),
        "extracted": n_extracted,
        "skipped": n_skipped,
        "manifest": manifest_path,
        "out_dir": os.path.abspath(out_dir),
    }


def _parse_bandpass(val: str | None) -> tuple[float, float] | None:
    if not val:
        return None
    parts = [p.strip() for p in val.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("bandpass must be 'low_hz,high_hz' (e.g. 2000,24000)")
    lo, hi = float(parts[0]), float(parts[1])
    if lo < 0 or hi <= lo:
        raise argparse.ArgumentTypeError("bandpass requires 0 <= low_hz < high_hz")
    return (lo, hi)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DELPHINUS streaming bulk segment slicer (BirdNET segments.py equivalent)")
    ap.add_argument("--detections", required=True, help="Path to .jsonl (batch_scan), .csv, or Raven Pro .txt")
    ap.add_argument("--audio-dir", default="", help="Root folder containing source .wav/.flac files")
    ap.add_argument("--out", required=True, help="Output directory for sliced segments and manifest")
    ap.add_argument("--min-conf", type=float, default=0.60, help="Minimum detection confidence (default: 0.60)")
    ap.add_argument("--pad", type=float, default=0.5, help="Padding seconds on each side (default: 0.5)")
    ap.add_argument("--max-per-class", type=int, default=200, help="Max clips per class (default: 200; 0=unlimited)")
    ap.add_argument("--sort", choices=["confidence", "time"], default="confidence", help="Sort order before cap")
    ap.add_argument("--verified-only", action="store_true", help="Only extract HITL-confirmed detections")
    ap.add_argument("--bandpass", default=None, help="Optional zero-phase bandpass 'low_hz,high_hz' (e.g. 2000,24000)")
    ap.add_argument("--time-expand", type=float, default=1.0, help="Time-expansion factor (>1.0 slows ultrasonic calls)")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.detections):
        print(f"error: detections file not found: {args.detections}", file=sys.stderr)
        return 2
    if args.pad < 0:
        print("error: --pad must be >= 0", file=sys.stderr)
        return 2
    if args.time_expand <= 0 or args.time_expand > 16.0:
        print("error: --time-expand must be in (0, 16]", file=sys.stderr)
        return 2

    bp = _parse_bandpass(args.bandpass) if args.bandpass else None
    summary = extract_segments(
        args.detections,
        args.audio_dir,
        args.out,
        min_conf=args.min_conf,
        pad=args.pad,
        max_per_class=args.max_per_class,
        sort_by=args.sort,
        verified_only=args.verified_only,
        bandpass_hz=bp,
        time_expand=args.time_expand,
    )
    print(
        f"extracted {summary['extracted']} segments "
        f"(skipped {summary['skipped']}, from {summary['total_detections']} detections) -> {summary['manifest']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
