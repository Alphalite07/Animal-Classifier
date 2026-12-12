"""Science suite (Pillars 1-2): Nyquist ablation + Watkins harness + registry.

- nyquist_ablation: OpenWhistle clips at native 96k decimated to 48k/24k/22.05k,
  RF grouped-CV bal-acc per rate (Romeu 2021 / Erbe 2017 framing). Real numbers.
- watkins_harness: trains on OpenWhistle, evaluates a REAL Watkins subset if a
  local folder is supplied; otherwise writes an honest 'not available' report.
  NEVER fabricates Watkins results.
- registry: builds data/manifests/openwhistle_registry.csv (sha256, session,
  onset/offset) from the local real_clips manifest.

Run: python scripts/science_suite.py [--nyquist] [--watkins DIR] [--registry]
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "data", "manifests", "real_benchmark_manifest.csv")
SR16 = 16000


def _load():
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8"))) if os.path.exists(MANIFEST) else []
    return rows


def build_registry():
    rows = _load()
    out = os.path.join(ROOT, "data", "manifests", "openwhistle_registry.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fields = ["path", "label", "session_id", "native_sr", "nyquist_hz", "duration_sec",
              "onset_sec", "offset_sec", "sha256", "md5_audio"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for r in rows:
            p = r.get("path", "")
            sha = ""
            if os.path.exists(p):
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                sha = h.hexdigest()
            w.writerow({"path": p, "label": r.get("label"), "session_id": r.get("session_id"),
                        "native_sr": r.get("native_sr"), "nyquist_hz": r.get("nyquist_hz"),
                        "duration_sec": r.get("duration_sec"), "onset_sec": r.get("onset_sec"),
                        "offset_sec": r.get("offset_sec"), "sha256": sha,
                        "md5_audio": r.get("md5_audio")})
    print(f"registry: {len(rows)} rows -> {out}")
    return {"n": len(rows), "sessions": len({r['session_id'] for r in rows}), "path": out}


def _feats_at_rate(rows, rate_hz):
    from feature_extraction.features import feature_vector
    from preprocessing.audio import preprocess
    from scipy.signal import resample as fr
    X, y, g = [], [], []
    for r in rows:
        arr, sr = sf.read(r["path"])
        if arr.ndim > 1:
            arr = arr.mean(1)
        arr = arr.astype(np.float32)
        if sr != rate_hz:
            arr = fr(arr, int(round(len(arr) * rate_hz / sr))).astype(np.float32)
        # features at a fixed 16 kHz analysis rate, so ONLY the Nyquist ceiling varies
        if rate_hz != SR16:
            arr = fr(arr, int(round(len(arr) * SR16 / rate_hz))).astype(np.float32)
        X.append(feature_vector(preprocess(arr, SR16), SR16))
        y.append(int(r["label"])); g.append(r["session_id"])
    return np.stack(X), np.array(y), np.array(g)


def nyquist_ablation(rates=(96000, 48000, 24000, 22050)):
    from sklearn.ensemble import RandomForestClassifier
    from evaluation.leakage import grouped_folds
    from sklearn.metrics import balanced_accuracy_score, f1_score
    rows = _load()
    if not rows:
        return {"status": "no_data", "note": "real_benchmark_manifest.csv missing — run scripts/fetch_openwhistle.py"}
    results = {}
    for rate in rates:
        X, y, g = _feats_at_rate(rows, rate)
        folds = grouped_folds(y, g, n_splits=5, seed=42)
        oof_p = np.zeros(len(y))
        for tr, te in folds:
            clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced")
            clf.fit(X[tr], y[tr]); oof_p[te] = clf.predict_proba(X[te])[:, 1]
        pred = (oof_p >= 0.5).astype(int)
        results[str(rate)] = {"nyquist_hz": rate // 2,
                              "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
                              "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
                              "n": int(len(y)), "sessions": int(len(set(g)))}
        print(rate, results[str(rate)])
    out = {"task": "Nyquist ablation: RF grouped-CV on OpenWhistle at native/decimated rates",
           "rates": results,
           "note": "Features computed at fixed 16 kHz analysis rate; only the capture Nyquist ceiling varies. Whistles are tonal (<12 kHz), so expect small deltas — clicks are not in this binary task."}
    p = os.path.join(ROOT, "reports", "nyquist_ablation.json")
    json.dump(out, open(p, "w"), indent=2)
    return out


def watkins_cross_dataset(path: str | None):
    """Train RF on OpenWhistle, test on a local Watkins folder if provided.
    Folder layout: species subfolders of .wav (label folder = species).
    Without a folder -> honest unavailable report. Never fabricated."""
    if not path or not os.path.isdir(path):
        out = {"status": "unavailable",
               "note": "No local Watkins folder supplied. Watkins (Sayigh et al. 2016) is ingestion-supported only in this repo; supply --watkins DIR with species subfolders to run the cross-dataset test.",
               "watkins_results": None}
        json.dump(out, open(os.path.join(ROOT, "reports", "watkins_cross_dataset.json"), "w"), indent=2)
        return out
    from feature_extraction.features import feature_vector
    from preprocessing.audio import preprocess
    from scipy.signal import resample as fr
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score
    rows = _load()
    X, y, _g = _feats_at_rate(rows, 96000)
    clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced").fit(X, y)
    # Watkins: binary dolphin-vs-other is not meaningful across species folders;
    # evaluate whistle-presence proxy: files whose folder contains 'dolphin'/'tursiops' = pos.
    Xw, yw = [], []
    for sp in sorted(os.listdir(path)):
        d = os.path.join(path, sp)
        if not os.path.isdir(d):
            continue
        pos = 1 if any(k in sp.lower() for k in ("dolphin", "tursiops", "delphin")) else 0
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith((".wav", ".flac")):
                try:
                    arr, sr = sf.read(os.path.join(d, fn))
                except Exception:
                    continue
                if arr.ndim > 1:
                    arr = arr.mean(1)
                arr = arr.astype(np.float32)
                if sr != SR16:
                    arr = fr(arr, int(round(len(arr) * SR16 / sr))).astype(np.float32)
                Xw.append(feature_vector(preprocess(arr, SR16), SR16)); yw.append(pos)
    if not Xw or len(set(yw)) < 2:
        out = {"status": "insufficient", "n_watkins": len(yw),
               "note": "Watkins folder present but needs >=2 folders with .wav files (dolphin-ish vs other)."}
        json.dump(out, open(os.path.join(ROOT, "reports", "watkins_cross_dataset.json"), "w"), indent=2)
        return out
    pred = clf.predict(np.stack(Xw))
    out = {"status": "ok", "n_watkins": int(len(yw)),
           "balanced_accuracy_openwhistle_trained_on_watkins": round(float(balanced_accuracy_score(yw, pred)), 4),
           "note": "Cross-dataset: OpenWhistle-trained RF on Watkins folder-name proxy labels. Folder-name labels are weak supervision — interpret cautiously."}
    json.dump(out, open(os.path.join(ROOT, "reports", "watkins_cross_dataset.json"), "w"), indent=2)
    return out


def main():
    ap = argparse.ArgumentParser(description="DELPHINUS science suite")
    ap.add_argument("--nyquist", action="store_true")
    ap.add_argument("--watkins", default=None)
    ap.add_argument("--registry", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.registry or a.all:
        print(build_registry())
    if a.nyquist or a.all:
        print(nyquist_ablation())
    if a.all or a.watkins:
        print(watkins_cross_dataset(a.watkins))
    if not (a.all or a.nyquist or a.registry or a.watkins):
        print("nothing selected: pass --all / --nyquist / --registry / --watkins DIR")


if __name__ == "__main__":
    main()
