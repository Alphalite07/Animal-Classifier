"""Real Google Perch 2.0 ONNX linear probe on OpenWhistle (grouped 5-fold CV).

Evaluates the Apache-2.0 ONNX release `justinchuby/Perch-onnx` (1536-dim frozen
embeddings, 5 s @ 32 kHz) on the exact same 480-clip / 189-session OpenWhistle
manifest used by RF, SmallCNN+TimeRoll, and Wav2Vec2.

Computes:
  - Session-grouped 5-fold CV: Accuracy, Balanced Accuracy, Macro-F1, ECE, Brier
  - Random 5-fold CV leakage diagnostic (Leakage Gap = random - grouped)
  - McNemar exact test vs Random Forest OOF on identical grouped folds
  - Per-clip CPU embedding latency

Usage:
  python scripts/benchmark_perch.py [--time-expand 1.0] [--batch-size 8]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluation.leakage import audit_sessions, grouped_folds, random_folds
from evaluation.metrics import full_report, mcnemar_test
from models.foundation_probe import probe_cv
from models.perch_onnx import Perch2OnnxExtractor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "data", "manifests", "real_benchmark_manifest.csv")
OUT_JSON = os.path.join(ROOT, "reports", "perch_benchmark.json")
OUT_NPZ = os.path.join(ROOT, "checkpoints", "real_perch_oof.npz")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark Google Perch 2.0 ONNX on OpenWhistle")
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--model-path", default=None, help="Optional local path to perch_v2*.onnx")
    ap.add_argument("--time-expand", type=float, default=1.0, help="Optional time-expansion factor (e.g. 2.0)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--no-download", action="store_true", help="Do not attempt Hugging Face Hub download")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.manifest):
        print(f"error: manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    with open(args.manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    g = np.array([r["session_id"] for r in rows])
    native_sr = int(rows[0]["native_sr"])

    arrs = []
    for r in rows:
        a, _sr = sf.read(r["path"])
        if a.ndim > 1:
            a = a.mean(axis=1)
        arrs.append(a.astype(np.float32))

    ext = Perch2OnnxExtractor(model_path=args.model_path)
    if not ext.load(allow_download=not args.no_download):
        out = {
            "status": "not_downloaded",
            "model_id": f"{ext.repo_id}/{ext.filename}",
            "time_expand": args.time_expand,
            "error": ext.load_error,
            "run_command": "python scripts/benchmark_perch.py",
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(json.dumps(out, indent=2))
        return 1

    print(f"Loaded Perch 2.0 ONNX from {ext.model_path}; embedding {len(arrs)} clips (sr={native_sr}, te={args.time_expand}x)...")
    emb = ext.embed(arrs, native_sr, batch_size=args.batch_size, time_expand=args.time_expand)

    g_folds = grouped_folds(y, g, n_splits=5, seed=42)
    audit_sessions(g_folds, g)
    r_folds = random_folds(y, n_splits=5, seed=42)
    oof_grouped = probe_cv(emb, y, g_folds)
    oof_random = probe_cv(emb, y, r_folds)

    rep_grouped = full_report(y, oof_grouped, ["noise", "whistle"])
    rep_random = full_report(y, oof_random, ["noise", "whistle"])
    leakage_gap = round(float(rep_random["balanced_accuracy"] - rep_grouped["balanced_accuracy"]), 4)

    rf_path = os.path.join(ROOT, "checkpoints", "real_rf_oof.npz")
    mc = None
    if os.path.isfile(rf_path):
        rf = np.load(rf_path)
        if len(rf["y"]) == len(y):
            mc = mcnemar_test(y, oof_grouped.argmax(1), rf["prob"].argmax(1))

    out = {
        "status": "ok",
        "model_id": f"{ext.repo_id}/{os.path.basename(ext.model_path or ext.filename)}",
        "kind": "perch_2_onnx",
        "emb_dim": int(emb.shape[1]),
        "time_expand": float(args.time_expand),
        "latency_per_clip_s": ext.latency_per_clip_s,
        "n": int(len(y)),
        "sessions": int(len(set(g))),
        "native_sr": native_sr,
        "grouped_oof": rep_grouped,
        "random_oof": {
            "accuracy": rep_random["accuracy"],
            "balanced_accuracy": rep_random["balanced_accuracy"],
            "macro_f1": rep_random["macro_f1"],
        },
        "leakage_gap_bal_acc": leakage_gap,
        "mcnemar_vs_rf": mc,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    np.savez(OUT_NPZ, y=y, prob=oof_grouped, emb=emb)

    print("Grouped 5-fold OOF:", {k: rep_grouped[k] for k in ["accuracy", "balanced_accuracy", "macro_f1", "ece", "brier_score"]})
    print(f"Leakage gap (random - grouped bal_acc): {leakage_gap:+.4f}")
    print(f"Latency: {ext.latency_per_clip_s} s/clip | McNemar vs RF: {mc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
