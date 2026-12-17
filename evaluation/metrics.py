"""Gold-standard-style evaluation: accuracy, per-class/macro/weighted F1,
confusion matrix, ROC/PR AUC (one-vs-rest), calibration (ECE), false-positive
rate, abstention coverage, and bootstrap confidence intervals."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             roc_auc_score, average_precision_score, f1_score)


def expected_calibration_error(y_true, probs, n_bins=10):
    conf = probs.max(1); pred = probs.argmax(1); correct = (pred == y_true)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        m = (conf >= lo) & (conf < hi) if i < n_bins - 1 else (conf >= lo) & (conf <= hi)
        if m.sum():
            ece += (m.sum() / len(y_true)) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def bootstrap_ci(y_true, probs, metric_fn, n_boot=200, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(metric_fn(y_true[idx], probs[idx]))
        except Exception:
            continue
    if not vals:
        return (float("nan"), float("nan"))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def brier_score_multiclass(y_true, probs) -> float:
    """Multiclass Brier score in [0, 2]: mean squared L2 error between one-hot truth
    and predicted probability vectors (for K=2 binary tasks, equals 2x binary Brier)."""
    n, k = probs.shape
    onehot = np.zeros_like(probs); onehot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """McNemar paired test (exact binomial on discordant pairs) comparing
    model A vs B predictions on the same samples."""
    from scipy.stats import binomtest
    a_correct = pred_a == y_true; b_correct = pred_b == y_true
    b01 = int(np.sum(a_correct & ~b_correct))   # A right, B wrong
    b10 = int(np.sum(~a_correct & b_correct))   # A wrong, B right
    n = b01 + b10
    p = float(binomtest(min(b01, b10), n, 0.5).pvalue) if n else 1.0
    return {"a_only_correct": b01, "b_only_correct": b10, "discordant": n, "p_value": p,
            "note": "exact two-sided binomial McNemar; p<0.05 significant at alpha=0.05"}


def full_report(y_true, probs, class_names, abstain_thresh=0.55, seed=42) -> dict:
    pred = probs.argmax(1)
    from sklearn.metrics import balanced_accuracy_score
    rep = {"accuracy": float(accuracy_score(y_true, pred)),
           "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
           "brier_score": brier_score_multiclass(y_true, probs),
           "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
           "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
           "ece": expected_calibration_error(y_true, probs),
           "classes": list(class_names),
           "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
           "per_class_f1": [float(x) for x in f1_score(y_true, pred, average=None, zero_division=0)],
           "classification_report": classification_report(y_true, pred, labels=list(range(len(class_names))),
                                                          target_names=class_names,
                                                          zero_division=0)}
    # one-vs-rest AUCs (only where both classes present)
    try:
        from sklearn.preprocessing import label_binarize
        yb = label_binarize(y_true, classes=list(range(len(class_names))))
        rep["roc_auc_macro"] = float(roc_auc_score(yb, probs, average="macro", multi_class="ovr"))
        rep["pr_auc_macro"] = float(average_precision_score(yb, probs, average="macro"))
    except Exception as e:
        rep["roc_auc_macro"] = rep["pr_auc_macro"] = None
        rep["auc_note"] = str(e)
    # false-positive rate (one-vs-rest false alarm per non-target)
    cm_full = np.zeros((len(class_names), len(class_names)))
    _cm = np.array(rep["confusion_matrix"], dtype=float)
    _labs = sorted(set(y_true) | set(pred))
    for i, a in enumerate(_labs):
        for j, b in enumerate(_labs):
            cm_full[a, b] = _cm[i, j]
    rep["confusion_matrix"] = cm_full.astype(int).tolist()
    cm = cm_full
    fprs = []
    for c in range(len(class_names)):
        fp = cm[:, c].sum() - cm[c, c]
        tn = cm.sum() - cm[c, :].sum() - cm[:, c].sum() + cm[c, c]
        fprs.append(float(fp / (fp + tn)) if fp + tn > 0 else 0.0)
    rep["per_class_fpr"] = fprs
    # abstention
    conf = probs.max(1)
    keep = conf >= abstain_thresh
    rep["abstention"] = {"threshold": abstain_thresh,
                         "coverage": float(keep.mean()),
                         "accuracy_when_answered": float((pred[keep] == y_true[keep]).mean()) if keep.any() else None}
    lo, hi = bootstrap_ci(y_true, probs, lambda yt, pr: f1_score(yt, pr.argmax(1), average="macro", zero_division=0), seed=seed)
    rep["macro_f1_95ci"] = [lo, hi]
    rep["n"] = int(len(y_true))
    return rep
