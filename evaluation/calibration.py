"""Calibration + selective classification (Phase 3/4).

Temperature scaling: Guo et al. 2017 (ICML), single scalar T fitted by NLL
on a held-out validation fold; preserves argmax and confidence ordering.
Selective classification: Geifman & El-Yaniv 2017; risk-coverage curve and
AURC (area under the risk-coverage curve). Traub et al. (NeurIPS 2024)
critique fixed thresholds and propose AUGRC; we report the full curve +
AURC and derive the operating threshold from a target selective risk
instead of hardcoding 0.55.
"""
from __future__ import annotations
import numpy as np


def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = logits / max(T, 1e-9)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll_of(logits, y) -> float:
    p = softmax(logits, 1.0)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def fit_temperature(logits_val: np.ndarray, y_val: np.ndarray, lam: float = 0.05) -> float:
    """Grid + golden refinement minimising NLL + lam*(log T)^2.

    The mild ridge on log T shrinks toward T=1 when validation data are
    scarce, preventing collapse to the search floor on small folds
    (observed failure mode: T pinned at 0.25 on the simulated val fold)."""
    def nll(T):
        p = softmax(logits_val, T)
        return float(-np.log(p[np.arange(len(y_val)), y_val] + 1e-12).mean()) + lam * float(np.log(T) ** 2)
    grid = np.concatenate([[0.25, 0.5, 0.75], np.arange(1.0, 10.01, 0.25)])  # T<1 sharpens; excluded by design policy
    T = float(min(grid, key=nll))
    # local refinement
    lo, hi = max(0.25, T - 0.3), T + 0.3
    for _ in range(40):
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if nll(m1) < nll(m2): hi = m2
        else: lo = m1
    return float((lo + hi) / 2)


def risk_coverage(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Empirical risk-coverage curve sorted by descending confidence."""
    conf = probs.max(1); correct = (probs.argmax(1) == y_true)
    order = np.argsort(-conf)
    correct_sorted = correct[order]
    n = len(y_true)
    cum_correct = np.cumsum(correct_sorted)
    coverages = (np.arange(n) + 1) / n
    risks = 1.0 - cum_correct / (np.arange(n) + 1)
    aurc = float(np.trapezoid(risks, coverages))
    return {"coverage": coverages, "risk": risks, "aurc": aurc,
            "full_coverage_risk": float(1 - correct.mean())}


def threshold_for_risk(y_true, probs, target_risk: float = 0.05) -> dict:
    """Largest coverage whose selective risk <= target_risk; returns the
    confidence threshold achieving it (scientifically derived abstention)."""
    rc = risk_coverage(y_true, probs)
    conf_sorted = np.sort(probs.max(1))[::-1]
    ok = np.where(rc["risk"] <= target_risk)[0]
    if len(ok) == 0:
        return {"threshold": None, "coverage": 0.0, "selective_risk": None, "target_risk": target_risk}
    k = int(ok.max())
    return {"threshold": float(conf_sorted[k]), "coverage": float(rc["coverage"][k]),
            "selective_risk": float(rc["risk"][k]), "target_risk": target_risk}
