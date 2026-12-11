import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datasets.synthetic import build_dataset, CLASSES
from feature_extraction.features import feature_vector, log_mel, pcen, mel_power
from evaluation.leakage import grouped_folds, audit_sessions, leakage_diagnostic
from evaluation.calibration import fit_temperature, softmax, risk_coverage, threshold_for_risk
from evaluation.metrics import brier_score_multiclass, mcnemar_test


def test_zero_session_leakage_in_grouped_folds():
    _, y, g = build_dataset(30, seed=1)
    folds = grouped_folds(y, g, n_splits=3, seed=42)
    rep = audit_sessions(folds, g)
    assert rep["passed"] and not rep["violations"]


def test_audit_detects_leakage():
    y = np.array([0, 0, 1, 1]); g = np.array([1, 1, 2, 2])
    bad = [(np.array([0, 2]), np.array([1, 3]))]  # session 1 and 2 both split
    try:
        audit_sessions(bad, g)
        assert False, "audit should have raised"
    except AssertionError as e:
        assert "FAILED" in str(e)


def test_reproducibility_fixed_seed():
    X1, y1, g1 = build_dataset(12, seed=7)
    X2, y2, g2 = build_dataset(12, seed=7)
    assert np.allclose(X1, X2) and (y1 == y2).all() and (g1 == g2).all()


def test_pcen_and_logmel_invariants():
    X, _, _ = build_dataset(6, seed=2)
    lm = log_mel(X[0]); pc = pcen(mel_power(X[0]))
    assert lm.shape == pc.shape == (64, lm.shape[1])
    assert np.isfinite(lm).all() and np.isfinite(pc).all() and not np.isnan(pc).any()


def test_temperature_scaling_preserves_argmax_and_bounds():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(50, 4)) * 3
    y = logits.argmax(1)
    T = fit_temperature(logits, y)
    assert T >= 0.25
    p1 = softmax(logits, 1.0); pT = softmax(logits, T)
    assert (p1.argmax(1) == pT.argmax(1)).all()
    assert np.allclose(pT.sum(1), 1.0)


def test_risk_coverage_and_threshold_edges():
    y = np.array([0, 1, 2, 3] * 10)
    probs = np.full((40, 4), 0.05); probs[np.arange(40), y] = 0.85
    rc = risk_coverage(y, probs)
    assert rc["aurc"] < 0.05 and len(rc["coverage"]) == 40
    thr = threshold_for_risk(y, probs, target_risk=0.05)
    assert thr["threshold"] is not None and thr["coverage"] > 0.9
    # degenerate: all wrong at low confidence -> no attainable threshold
    bad = np.full((40, 4), 0.25)
    assert threshold_for_risk((y + 1) % 4, bad, 0.05)["threshold"] is None


def test_brier_and_mcnemar():
    p = np.eye(4)[[0, 1, 2, 3]]
    assert brier_score_multiclass(np.array([0, 1, 2, 3]), p) == 0.0
    m = mcnemar_test(np.array([0, 0, 0, 0]), np.array([0, 0, 0, 1]), np.array([1, 1, 1, 0]))
    assert m["a_only_correct"] == 3 and m["b_only_correct"] == 1


def test_temperature_regularization_shrinks_to_one():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(8, 4)) * 4  # tiny val fold: must not collapse to floor
    y = rng.integers(0, 4, 8)
    T = fit_temperature(logits, y, lam=0.5)
    assert T >= 0.25 and abs(np.log(T)) < 2.0


def test_foundation_probe_import_and_gradcam_shape():
    from models.foundation_probe import FoundationExtractor, CANDIDATES
    assert CANDIDATES and FoundationExtractor().model is None  # lazy: no download on import
    from models.cnn import SmallCNN
    from models.gradcam import gradcam_smallcnn
    m = SmallCNN(4).eval()
    lm = np.zeros((64, 40), dtype=np.float32)
    cam = gradcam_smallcnn(m, lm)
    assert cam.shape == (64, 40) and np.isfinite(cam).all()


def test_leakage_diagnostic_runs_on_synthetic():
    from sklearn.ensemble import RandomForestClassifier
    X, y, g = build_dataset(30, seed=42)
    F = np.stack([feature_vector(x) for x in X])
    d = leakage_diagnostic(lambda: RandomForestClassifier(n_estimators=50, random_state=0, n_jobs=-1),
                           F, y, g)
    assert d["audit"]["passed"] and "leakage_gap_balanced_pp" in d
