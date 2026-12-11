"""Real-audio CNN ablations: LogMel vs PCEN, time-roll on/off (grouped CV).

Trains SmallCNN per fold on OpenWhistle real clips (binary whistle vs noise).
Reports grouped OOF balanced accuracy / macro-F1 per configuration.
This is the real-data retest of hypotheses that were negative on synthetic
data (E3/E4 in research/EXPERIMENTS.md).
"""
from __future__ import annotations
import csv, json, os, sys, time
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from feature_extraction.features import log_mel
from preprocessing.audio import preprocess
from evaluation.leakage import grouped_folds
from evaluation.metrics import full_report
from training.train_cnn import spec_augment

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "data", "manifests", "real_benchmark_manifest.csv")
SR16 = 16000


def load():
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    X, y, g = [], [], []
    for r in rows:
        a, sr = sf.read(r["path"])
        if a.ndim > 1: a = a.mean(1)
        if sr != SR16:
            from scipy.signal import resample as fr
            a = fr(a.astype(np.float32), int(round(len(a) * SR16 / sr)))
        X.append(preprocess(a.astype(np.float32), SR16)); y.append(int(r["label"])); g.append(r["session_id"])
    return np.stack(X), np.array(y), np.array(g)


def train_fold(Ftr, ytr, Fte, time_roll: bool, seed=0, epochs=12):
    import torch
    import torch.nn as nn
    from models.cnn import SmallCNN
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SmallCNN(2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        model.train(); perm = rng.permutation(len(ytr))
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            xb = np.stack([spec_augment(Ftr[j], rng) for j in idx])
            if time_roll:
                xb = np.stack([np.roll(x, int(rng.integers(-8, 9)), axis=1) for x in xb])
            logits, _ = model(torch.tensor(xb.astype(np.float32)))
            loss = nn.functional.cross_entropy(logits, torch.tensor(ytr[idx]))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(Fte.astype(np.float32)))[0], 1).numpy()


def run_config(name, mode, time_roll, F_cache, y, folds):
    F = F_cache[mode]
    oof = np.zeros((len(y), 2))
    t0 = time.time()
    for fi, (tr, te) in enumerate(folds):
        oof[te] = train_fold(F[tr], y[tr], F[te], time_roll, seed=fi)
    rep = full_report(y, oof, ["noise", "whistle"])
    print(f"{name}: bal-acc={rep['balanced_accuracy']:.3f} macroF1={rep['macro_f1']:.3f} ECE={rep['ece']:.3f} ({time.time()-t0:.0f}s)")
    return {"config": name, "mode": mode, "time_roll": time_roll, "report": rep}


def main():
    X, y, g = load()
    folds = grouped_folds(y, g, n_splits=5, seed=42)
    cache = {"log": np.stack([log_mel(x, SR16, mode="log") for x in X]),
             "pcen": np.stack([log_mel(x, SR16, mode="pcen") for x in X])}
    results = [run_config("logmel", "log", False, cache, y, folds),
               run_config("logmel+timeroll", "log", True, cache, y, folds),
               run_config("pcen", "pcen", False, cache, y, folds)]
    out = {"task": "OpenWhistle real binary whistle vs noise, SmallCNN grouped 5-fold CV",
           "configs": results,
           "synthetic_counterparts": "PCEN synthetic acc 0.625 vs log 1.000 (E3); time-roll synthetic macro-F1 0.92->0.67 (E4)"}
    json.dump(out, open("reports/real_cnn_ablation.json", "w"), indent=2)
    print("saved reports/real_cnn_ablation.json")


if __name__ == "__main__":
    main()
