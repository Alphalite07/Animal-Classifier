"""Simple sklearn baseline (required comparator for every architecture):
RandomForest on the 179-d hand-crafted feature vector, grouped split."""
from __future__ import annotations
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from datasets.synthetic import build_dataset, CLASSES
from feature_extraction.features import feature_vector
from training.train_cnn import grouped_split
from evaluation.metrics import full_report


def run(seed=42, n_per_class=60):
    from sklearn.ensemble import RandomForestClassifier
    X, y, groups = build_dataset(n_per_class, seed=seed)
    F = np.stack([feature_vector(x) for x in X])
    (Ftr, ytr), (Fva, yva), (Fte, yte), _ = grouped_split(F, y, groups, seed)
    clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1,
                                 class_weight="balanced")
    clf.fit(Ftr, ytr)
    prob = clf.predict_proba(Fte)
    # align columns if a class went missing in train
    full = np.zeros((len(yte), len(CLASSES)))
    for j, c in enumerate(clf.classes_):
        full[:, c] = prob[:, j]
    rep = full_report(yte, full, CLASSES)
    os.makedirs("reports", exist_ok=True)
    with open("reports/sklearn_baseline_report.json", "w") as fh:
        json.dump(rep, fh, indent=2)
    np.savez("checkpoints/sklearn_baseline.npz", y_test=yte, prob_test=full,
             feature_dim=F.shape[1])
    print(json.dumps({k: rep[k] for k in ["accuracy", "macro_f1", "weighted_f1", "ece"]}, indent=2))
    return rep


if __name__ == "__main__":
    run()
