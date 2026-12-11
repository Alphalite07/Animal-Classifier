"""Leakage-proof CV + leakage diagnostic (Phase 2/3).

StratifiedGroupKFold grouped by session/tape (Frey 2026,
doi:10.32942/x2p68x: random Watkins splits inflated accuracy by up to
23 pp / balanced accuracy by 41 pp vs tape-grouped folds; OpenWhistle uses
session-level splits, Mustun et al. 2026 arXiv:2609.34839).

`leakage_diagnostic` runs the SAME classifier under grouped and random CV
and reports the inflation gap explicitly — the recommended reporting
practice from Frey (2026).
"""
from __future__ import annotations
import hashlib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def grouped_folds(y, groups, n_splits=5, seed=42):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def random_folds(y, n_splits=5, seed=42):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def audit_sessions(folds, groups, hashes=None) -> dict:
    """Assert zero session overlap and (optionally) zero duplicate-hash
    overlap between train and test in every fold. Returns audit summary;
    raises AssertionError on any violation."""
    groups = np.asarray(groups)
    report = {"n_folds": len(folds), "violations": [], "hash_violations": []}
    for i, (tr, te) in enumerate(folds):
        inter = set(groups[tr]) & set(groups[te])
        if inter:
            report["violations"].append({"fold": i, "sessions": sorted(map(str, inter))[:10]})
        if hashes is not None:
            hashes = np.asarray(hashes)
            hinter = set(hashes[tr]) & set(hashes[te])
            if hinter:
                report["hash_violations"].append({"fold": i, "n_hashes": len(hinter)})
    if report["violations"] or report["hash_violations"]:
        raise AssertionError(f"Leakage audit FAILED: {report}")
    report["passed"] = True
    return report


def cv_scores(make_clf, X, y, folds) -> dict:
    accs, bals, f1s = [], [], []
    for tr, te in folds:
        if len(np.unique(y[tr])) < 2 or len(te) == 0:
            continue
        clf = make_clf(); clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        bals.append(balanced_accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro", zero_division=0))
    return {"accuracy_mean": float(np.mean(accs)), "accuracy_sd": float(np.std(accs)),
            "balanced_accuracy_mean": float(np.mean(bals)), "balanced_accuracy_sd": float(np.std(bals)),
            "macro_f1_mean": float(np.mean(f1s)), "macro_f1_sd": float(np.std(f1s)),
            "n_folds_scored": len(accs)}


def leakage_diagnostic(make_clf, X, y, groups, hashes=None, seed=42) -> dict:
    gf = grouped_folds(y, groups, seed=seed)
    audit = audit_sessions(gf, groups, hashes)
    rf = random_folds(y, seed=seed)
    g = cv_scores(make_clf, X, y, gf)
    r = cv_scores(make_clf, X, y, rf)
    return {"grouped": g, "random": r, "audit": audit,
            "leakage_gap_accuracy_pp": round(100 * (r["accuracy_mean"] - g["accuracy_mean"]), 2),
            "leakage_gap_balanced_pp": round(100 * (r["balanced_accuracy_mean"] - g["balanced_accuracy_mean"]), 2),
            "protocol": "StratifiedGroupKFold by session vs StratifiedKFold random (Frey 2026)"}
