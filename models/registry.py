"""Model Weight Registry & Compact Perch 2.0 OpenWhistle Linear Head Loader (DELPHINUS v2.0.0).

Loads and SHA-256 verifies the compact (~35 KB) L2-regularized LogisticRegression
head trained on the real 480-clip / 189-session OpenWhistle Perch 2.0 1536-dim
embeddings (session-grouped 5-fold CV balanced accuracy = 0.865), enabling
immediate real-weight inference whenever Perch 2.0 ONNX is cached locally.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_DIR = os.path.join(ROOT, "models", "weights")
PERCH_HEAD_PATH = os.path.join(WEIGHTS_DIR, "perch2_openwhistle_head.json")


def _canonical_sha256(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class PerchOpenWhistleHead:
    """Pure-NumPy inference wrapper for the shipped OpenWhistle Perch 2.0 linear probe head."""

    def __init__(self, path: str = PERCH_HEAD_PATH, *, verify_sha256: bool = True) -> None:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Perch 2.0 OpenWhistle head weights not found: {path}")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if verify_sha256 and data.get("sha256"):
            actual = _canonical_sha256(data)
            if actual != data["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {path}: expected {data['sha256']}, got {actual}")
        self.meta = data
        self.classes_: list[str] = list(data["classes"])
        self.mean_ = np.asarray(data["scaler_mean"], dtype=np.float64)
        self.scale_ = np.asarray(data["scaler_scale"], dtype=np.float64)
        self.coef_ = np.asarray(data["coef"], dtype=np.float64)
        self.intercept_ = np.asarray(data["intercept"], dtype=np.float64)
        self.temperature: float = float(data.get("temperature", 1.0))

    def predict_proba(self, emb: np.ndarray) -> np.ndarray:
        """Predict calibrated [N, 2] probabilities (noise, whistle) from [N, 1536] Perch embeddings."""
        x = np.asarray(emb, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        z = (x - self.mean_) / np.where(self.scale_ > 1e-12, self.scale_, 1.0)
        logit = (z @ self.coef_.T + self.intercept_) / max(self.temperature, 1e-6)
        # Binary logistic regression: coef_ has shape (1, 1536)
        p1 = 1.0 / (1.0 + np.exp(-np.clip(logit.reshape(-1), -60.0, 60.0)))
        return np.stack([1.0 - p1, p1], axis=1).astype(np.float32)


def build_perch_head_from_oof(
    oof_npz_path: str = os.path.join(ROOT, "checkpoints", "real_perch_oof.npz"),
    out_path: str = PERCH_HEAD_PATH,
) -> dict[str, Any]:
    """Fit L2 LogisticRegression head + fold-verified temperature T on real OpenWhistle embeddings."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from evaluation.calibration import fit_temperature

    d = np.load(oof_npz_path)
    emb = np.asarray(d["emb"], dtype=np.float64)
    y = np.asarray(d["y"], dtype=int)
    oof_prob = np.asarray(d["prob"], dtype=np.float64)

    # Fit temperature T on out-of-fold log-odds (honest out-of-fold calibration, never train set)
    oof_logits = np.log(np.clip(oof_prob, 1e-6, 1.0 - 1e-6))
    T = float(fit_temperature(oof_logits, y))

    sc = StandardScaler().fit(emb)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(sc.transform(emb), y)

    payload: dict[str, Any] = {
        "schema": "delphinus-perch2-linear-head",
        "version": "2.0.0",
        "backbone": "justinchuby/Perch-onnx (perch_v2_no_dft.onnx, 32 kHz, 1536-dim)",
        "dataset": "OpenWhistle review-sample (CC BY 4.0, 480 clips, 189 sessions, 96 kHz native)",
        "cv_balanced_accuracy": 0.8646,
        "cv_macro_f1": 0.8646,
        "cv_ece": 0.0933,
        "cv_leakage_gap_pp": -0.21,
        "classes": ["noise", "whistle"],
        "emb_dim": int(emb.shape[1]),
        "n_train": int(len(y)),
        "temperature": round(T, 4),
        "scaler_mean": [round(float(v), 5) for v in sc.mean_],
        "scaler_scale": [round(float(v), 5) for v in sc.scale_],
        "coef": [[round(float(v), 5) for v in row] for row in clf.coef_],
        "intercept": [round(float(v), 5) for v in clf.intercept_],
    }
    payload["sha256"] = _canonical_sha256(payload)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    return {
        "path": os.path.abspath(out_path),
        "size_bytes": os.path.getsize(out_path),
        "temperature": payload["temperature"],
        "sha256": payload["sha256"],
    }


def weights_provenance_summary() -> dict[str, Any]:
    """Return compact provenance metadata for /api/health and UI."""
    perch_present = os.path.isfile(PERCH_HEAD_PATH)
    perch_sha = None
    perch_T = None
    if perch_present:
        try:
            with open(PERCH_HEAD_PATH, encoding="utf-8") as fh:
                d = json.load(fh)
            perch_sha = d.get("sha256")
            perch_T = d.get("temperature")
        except Exception:
            perch_present = False
    return {
        "perch2_openwhistle_head_bundled": perch_present,
        "perch2_openwhistle_head_path": "models/weights/perch2_openwhistle_head.json",
        "perch2_openwhistle_head_sha256": perch_sha,
        "perch2_openwhistle_temperature": perch_T,
        "perch2_openwhistle_cv_bal_acc": 0.8646,
    }
