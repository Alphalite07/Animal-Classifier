"""Foundation-model linear probe on real OpenWhistle audio (grouped CV)."""
from __future__ import annotations
import csv, json, os, sys
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.foundation_probe import FoundationExtractor, probe_cv
from evaluation.leakage import grouped_folds
from evaluation.metrics import full_report, mcnemar_test

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "data", "manifests", "real_benchmark_manifest.csv")


def main():
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    y = np.array([int(r["label"]) for r in rows]); g = np.array([r["session_id"] for r in rows])
    native_sr = int(rows[0]["native_sr"])

    arrs = []
    for r in rows:
        a, sr = sf.read(r["path"])
        if a.ndim > 1: a = a.mean(1)
        arrs.append(a.astype(np.float32))

    ext = FoundationExtractor()
    if not ext.load():
        out = {"status": "no_backbone_loaded", "errors": ext.load_errors}
        json.dump(out, open("reports/foundation_benchmark.json", "w"), indent=2)
        print(out); return
    emb = ext.embed(arrs, native_sr)
    folds = grouped_folds(y, g, n_splits=5, seed=42)
    oof = probe_cv(emb, y, folds)
    rep = full_report(y, oof, ["noise", "whistle"])
    # McNemar vs RF OOF on identical grouped folds
    rf = np.load("checkpoints/real_rf_oof.npz") if os.path.exists("checkpoints/real_rf_oof.npz") else None
    mc = None
    if rf is not None and len(rf["y"]) == len(y):
        mc = mcnemar_test(y, oof.argmax(1), rf["prob"].argmax(1))
    out = {"status": "ok", "model_id": ext.model_id, "kind": ext.kind,
           "n_params": ext.n_params, "emb_dim": ext.emb_dim,
           "latency_per_clip_s": ext.latency_per_clip_s,
           "n": int(len(y)), "sessions": int(len(set(g))), "native_sr": native_sr,
           "grouped_oof": rep, "mcnemar_vs_rf": mc, "load_errors": ext.load_errors}
    json.dump(out, open("reports/foundation_benchmark.json", "w"), indent=2)
    np.savez("checkpoints/real_foundation_oof.npz", y=y, prob=oof, emb=emb)
    print({k: rep[k] for k in ["accuracy", "balanced_accuracy", "macro_f1", "ece", "brier_score"]})
    print("model:", ext.model_id, "mcnemar:", mc)


if __name__ == "__main__":
    main()
