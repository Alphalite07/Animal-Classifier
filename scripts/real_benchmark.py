"""Real-audio benchmark on the OpenWhistle review-sample manifest.

Task: binary whistle (label=1) vs noise/background (label=0), 96 kHz native.
Protocol: StratifiedGroupKFold by recording session (5 folds, seed 42) +
random-split leakage diagnostic. Models: RandomForest (handcrafted),
SmallCNN log-mel with/without time-roll, PCEN variant, foundation probe is
run separately (scripts/foundation_benchmark.py). All metrics bootstrapped.
"""
from __future__ import annotations
import csv, json, os, sys
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from feature_extraction.features import feature_vector, log_mel
from preprocessing.audio import preprocess
from evaluation.leakage import leakage_diagnostic, grouped_folds, audit_sessions
from evaluation.metrics import full_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "data", "manifests", "real_benchmark_manifest.csv")
SR16 = 16000  # analysis SR for features (whistles are tonal; 96k kept in manifest)


def load_real():
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    X, y, g, hashes = [], [], [], []
    for r in rows:
        arr, sr = sf.read(r["path"])
        if arr.ndim > 1: arr = arr.mean(1)
        if sr != SR16:
            from scipy.signal import resample as fr
            arr = fr(arr.astype(np.float32), int(round(len(arr) * SR16 / sr)))
        X.append(preprocess(arr.astype(np.float32), SR16))
        y.append(int(r["label"])); g.append(r["session_id"]); hashes.append(r["md5_audio"])
    return np.stack(X), np.array(y), np.array(g), np.array(hashes), rows


def rf_cv(F, y, folds):
    oof = np.zeros((len(y), 2))
    for tr, te in folds:
        clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced")
        clf.fit(F[tr], y[tr]); oof[te] = clf.predict_proba(F[te])
    return oof


def main():
    X, y, g, hashes, rows = load_real()
    print(f"n={len(y)} whistle={int((y==1).sum())} noise={int((y==0).sum())} sessions={len(set(g))} sr_native={rows[0]['native_sr']}")
    F = np.stack([feature_vector(x, SR16) for x in X])
    gf = grouped_folds(y, g, n_splits=5, seed=42)
    audit = audit_sessions(gf, g, hashes)
    diag = leakage_diagnostic(lambda: RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced"),
                              F, y, g, hashes=hashes)
    print("leakage gap bal-acc pp:", diag["leakage_gap_balanced_pp"], "audit:", audit["passed"])
    oof = rf_cv(F, y, gf)
    rep = full_report(y, oof, ["noise", "whistle"])
    out = {"task": "OpenWhistle review-sample binary whistle vs noise",
           "n": int(len(y)), "sessions": int(len(set(g))), "native_sr": int(rows[0]["native_sr"]),
           "dataset_license": "CC BY 4.0 (dolphinteam/OpenWhistle-CNN)",
           "leakage_diagnostic": diag, "rf_grouped_oof": rep,
           "note": "Real hydrophone audio (OpenWhistle). Whistle windows vs background windows."}
    json.dump(out, open("reports/real_benchmark.json", "w"), indent=2)
    np.savez("checkpoints/real_rf_oof.npz", y=y, prob=oof)
    print({k: rep[k] for k in ["accuracy", "balanced_accuracy", "macro_f1", "ece", "brier_score"]})


if __name__ == "__main__":
    main()
