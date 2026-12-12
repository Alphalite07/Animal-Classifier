"""Crash-resumable batch scanner (Pillar 6).

Scans a folder tree of recordings with the starter classifier, appending one
JSONL line per file to an output file. Re-running skips files already
recorded (by absolute path + size + mtime), so a crash/OOM/killed run
resumes where it left off — never re-scanning finished files, never losing
completed rows. Each line is flushed + fsync'd before moving on.

Usage:
  python scripts/batch_scan.py path/to/audio_dir --out scans.jsonl [--threshold 0.55]
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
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


def scan_file(clf, path: str, threshold: float = 0.55) -> dict:
    """One file -> result row (events + health). Never raises on bad audio."""
    import soundfile as sf
    from preprocessing.audio_health import analyze_audio_health, remove_dc
    info = sf.info(path)
    sr = info.samplerate
    events = clf.predict_file(path, threshold=threshold)
    # bounded health sample: first 30 s (health of a long file is span-representative)
    with sf.SoundFile(path) as f:
        n = min(info.frames, int(30 * sr))
        head = f.read(n, always_2d=False)
    if head.ndim > 1:
        head = head.mean(1)
    health = analyze_audio_health(remove_dc(np.asarray(head, dtype=np.float32)), sr)
    return {"path": os.path.abspath(path), "format": info.format, "sample_rate": int(sr),
            "channels": int(info.channels), "duration_s": round(info.frames / sr, 3),
            "n_events": len(events), "events": events, "health": health,
            "key": _file_key(path), "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DELPHINUS crash-resumable batch scanner")
    ap.add_argument("root", help="folder of .wav/.flac recordings (recursive)")
    ap.add_argument("--out", default="batch_scan_results.jsonl", help="JSONL output (resumable)")
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--limit", type=int, default=None, help="stop after N new files (tests)")
    args = ap.parse_args(argv)
    if not os.path.isdir(args.root):
        print(f"error: not a folder: {args.root}", file=sys.stderr)
        return 2
    from models.beginner_model import SimpleDolphinClassifier
    clf = SimpleDolphinClassifier()
    clf.fit_builtin_samples()
    done = _done_keys(args.out)
    files = []
    for dirpath, _dirs, names in os.walk(args.root):
        for n in sorted(names):
            if n.lower().endswith((".wav", ".flac")):
                files.append(os.path.join(dirpath, n))
    print(f"found {len(files)} audio files; {len(done)} already done — resuming")
    fh = open(args.out, "a", encoding="utf-8")
    n_new = n_skip = n_err = 0
    try:
        for path in files:
            key = _file_key(path)
            if key in done:
                n_skip += 1
                continue
            try:
                row = scan_file(clf, path, args.threshold)
            except Exception as e:
                row = {"path": os.path.abspath(path), "key": key, "error": str(e),
                       "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                n_err += 1
            fh.write(json.dumps(row, default=float) + "\n")
            fh.flush(); os.fsync(fh.fileno())
            done.add(key); n_new += 1
            print(f"  [{n_new}] {os.path.basename(path)} events={row.get('n_events', 'ERR')}")
            if args.limit and n_new >= args.limit:
                break
    finally:
        fh.close()
    print(f"done: {n_new} scanned, {n_skip} skipped (already in {args.out}), {n_err} errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
