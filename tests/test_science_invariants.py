"""Math, Acoustic Physics, Statistical Logic & Research Gold-Standard Invariants.

Verifies:
  1. FFT & frequency axis exactness (8,000 Hz @ 48 kHz recovered within <1%)
  2. Mel filterbank Nyquist compliance (fmax <= sr/2, finite weights)
  3. DC-removed RMS/SNR physics (+6.02 dB on 2x signal amplitude; silence NaN-free)
  4. Zero-phase Butterworth bandpass attenuation (>20 dB out-of-band) & 0.25x time-expansion (4x freq shift)
  5. Zero-leakage grouped CV & probe_cv fold isolation
  6. Calibration/metric math (ECE in [0,1], multiclass Brier in [0,2], exact McNemar, AURC)
  7. Ocean-basin probability simplex invariants (all-zero hard-mask fallback, raw_probs immutable)
  8. ONNX FP32 + temperature-scaled softmax parity vs PyTorch (<1e-4)
  9. Static demo data sync integrity (all verified reports + 53 citations + 7 basins)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# --------------------------------------------------------- 1. FFT & Nyquist Physics
def test_fft_frequency_exactness_and_mel_nyquist():
    from feature_extraction.features import mel_filterbank, spectral_stats
    from preprocessing.contours import extract_whistle_contour

    sr = 48000
    t = np.arange(int(sr * 1.5), dtype=np.float32) / sr
    tone = (0.5 * np.sin(2.0 * np.pi * 8000.0 * t)).astype(np.float32)

    # Contour tracker & spectral peak must recover 8,000 Hz within <1% (+-80 Hz)
    c = extract_whistle_contour(tone, sr, n_fft=2048, hop=512)
    assert c["f0_median_hz"] is not None
    assert abs(c["f0_median_hz"] - 8000.0) < 80.0

    st = spectral_stats(tone, sr, n_fft=2048, hop=512)
    assert abs(st["peak_freq_hz"] - 8000.0) < 80.0

    # Mel filterbank strictly within [0, sr/2] and finite
    fb = mel_filterbank(sr, n_fft=1024, n_mels=64, fmin=50.0)
    assert fb.shape == (64, 513)
    assert np.isfinite(fb).all() and fb.min() >= 0.0 and fb.max() <= 1.0


# --------------------------------------------------------- 2. dB, DC & SNR Physics
def test_dc_removal_snr_6db_doubling_and_silence_safety():
    from preprocessing.audio_health import analyze_audio_health

    sr = 22050
    rng = np.random.default_rng(42)
    n = int(sr * 2.0)
    noise = (0.01 * rng.standard_normal(n)).astype(np.float32)
    t = np.arange(n, dtype=np.float32) / sr

    # Signal burst in second half so 10th percentile = noise floor, 90th percentile = signal
    burst = np.zeros(n, dtype=np.float32)
    burst[n // 2 :] = 0.2 * np.sin(2.0 * np.pi * 5000.0 * t[n // 2 :])

    h1 = analyze_audio_health(noise + burst, sr)
    h1_dc = analyze_audio_health(noise + burst + 0.30, sr)
    # DC offset must be reported accurately AND must NOT bias AC RMS or SNR
    assert abs(h1_dc["dc_offset"] - 0.30) < 0.01
    assert abs(h1["snr_db"] - h1_dc["snr_db"]) < 0.05
    assert abs(h1["rms"] - h1_dc["rms"]) < 1e-4

    # Doubling burst amplitude (over same noise floor) increases SNR by ~6.02 dB
    h2 = analyze_audio_health(noise + 2.0 * burst, sr)
    delta_db = h2["snr_db"] - h1["snr_db"]
    assert 5.5 <= delta_db <= 6.5, f"Expected ~6.02 dB SNR gain on 2x amplitude, got {delta_db:.2f} dB"

    # Zero-amplitude silence produces zero NaN/Inf
    sil = analyze_audio_health(np.zeros(sr, dtype=np.float32), sr)
    for k in ("rms", "peak", "dc_offset", "clipping_pct", "snr_db", "spectral_flatness", "bandwidth_hz"):
        assert np.isfinite(sil[k]), f"non-finite {k} on silence"


# --------------------------------------------------------- 3. Bandpass & Time-Expansion
def test_bandpass_stopband_attenuation_and_time_expansion_shift():
    from scipy.signal import resample
    from preprocessing.dsp import bandpass
    from preprocessing.contours import extract_whistle_contour

    sr = 48000
    t = np.arange(int(sr * 1.0), dtype=np.float32) / sr
    in_band = np.sin(2.0 * np.pi * 8000.0 * t).astype(np.float32)
    low_oob = np.sin(2.0 * np.pi * 500.0 * t).astype(np.float32)
    high_oob = np.sin(2.0 * np.pi * 20000.0 * t).astype(np.float32)

    y_in = bandpass(in_band, sr, 4000.0, 12000.0)
    y_lo = bandpass(low_oob, sr, 4000.0, 12000.0)
    y_hi = bandpass(high_oob, sr, 4000.0, 12000.0)

    rms = lambda x: float(np.sqrt(np.mean(x ** 2) + 1e-12))
    pass_db = 20.0 * np.log10(rms(y_in) / rms(in_band))
    lo_atten_db = 20.0 * np.log10(rms(low_oob) / rms(y_lo))
    hi_atten_db = 20.0 * np.log10(rms(high_oob) / rms(y_hi))

    assert abs(pass_db) < 1.0, f"In-band loss too large: {pass_db:.2f} dB"
    assert lo_atten_db > 20.0, f"Low stopband attenuation too weak: {lo_atten_db:.1f} dB"
    assert hi_atten_db > 20.0, f"High stopband attenuation too weak: {hi_atten_db:.1f} dB"

    # 0.25x time-expansion (4x resampling keeping nominal SR) shifts 8,000 Hz -> 2,000 Hz
    expanded = resample(in_band, len(in_band) * 4).astype(np.float32)
    c_exp = extract_whistle_contour(expanded, sr, n_fft=2048, hop=512)
    assert c_exp["f0_median_hz"] is not None
    assert abs(c_exp["f0_median_hz"] - 2000.0) < 30.0


# --------------------------------------------------------- 4. ML, Leakage & Calibration Math
def test_zero_leakage_probe_cv_and_calibration_metrics():
    from evaluation.calibration import risk_coverage
    from evaluation.leakage import audit_sessions, grouped_folds
    from evaluation.metrics import brier_score_multiclass, expected_calibration_error, mcnemar_test
    from models.foundation_probe import probe_cv

    rng = np.random.default_rng(42)
    n = 120
    y = np.array([0] * 60 + [1] * 60)
    groups = np.array([f"s{i // 4}" for i in range(n)])
    emb = rng.standard_normal((n, 32)).astype(np.float32)
    emb[y == 1] += 1.5

    folds = grouped_folds(y, groups, n_splits=5, seed=42)
    rep = audit_sessions(folds, groups)
    assert rep["passed"] and len(rep["violations"]) == 0

    oof = probe_cv(emb, y, folds)
    assert oof.shape == (n, 2)
    np.testing.assert_allclose(oof.sum(axis=1), np.ones(n), atol=1e-5)

    # ECE in [0, 1]; 0 for perfect predictions
    perfect = np.eye(2)[y]
    wrong = np.eye(2)[1 - y]
    assert expected_calibration_error(y, perfect) == 0.0
    assert 0.0 <= expected_calibration_error(y, oof) <= 1.0

    # Multiclass Brier in [0, 2]: 0.0 for perfect, 2.0 for completely wrong one-hot
    assert brier_score_multiclass(y, perfect) == 0.0
    assert abs(brier_score_multiclass(y, wrong) - 2.0) < 1e-6
    assert 0.0 <= brier_score_multiclass(y, oof) <= 2.0

    # Exact McNemar test
    same = mcnemar_test(y, y, y)
    assert same["p_value"] == 1.0 and same["discordant"] == 0
    pred_a = y.copy()
    pred_b = y.copy()
    pred_b[:20] = 1 - pred_b[:20]
    diff = mcnemar_test(y, pred_a, pred_b)
    assert diff["a_only_correct"] == 20 and diff["b_only_correct"] == 0 and diff["p_value"] < 1e-5

    # Risk-coverage: high-confidence subset has lower risk than full coverage on informative probs
    rc = risk_coverage(y, oof)
    assert rc["risk"][min(10, n - 1)] <= rc["full_coverage_risk"] + 1e-9
    assert 0.0 <= rc["aurc"] <= 1.0


# --------------------------------------------------------- 5. Ocean-Basin Probability Simplex
def test_ocean_filter_simplex_all_zero_fallback_and_immutability():
    from evaluation.ocean_filter import OceanBasinFilter

    bf = OceanBasinFilter()
    # Both species out-of-range in Arctic -> hard mask zeroes all -> graceful fallback, no NaN
    raw = {"Tursiops truncatus": 0.7, "Stenella longirostris": 0.3}
    raw_copy = dict(raw)
    res = bf.filter_probabilities(raw, basin="arctic", month=1, mode="hard")
    assert raw == raw_copy  # never mutated
    assert res["raw_probs"] == raw_copy
    vals = list(res["filtered_probs"].values())
    assert all(np.isfinite(v) and v >= 0.0 for v in vals)
    assert abs(sum(vals) - 1.0) < 1e-6


# --------------------------------------------------------- 6. ONNX Temperature Parity
def test_onnx_temperature_scaled_parity(tmp_path):
    import torch
    from models.cnn import SmallCNN
    from models.onnx_runtime import OnnxAcousticClassifier
    from scripts.export_onnx import export_small_cnn

    T = 1.75
    ckpt = str(tmp_path / "m.pt")
    onnx_out = str(tmp_path / "m.onnx")
    torch.manual_seed(11)
    m = SmallCNN(4)
    torch.save(m.state_dict(), ckpt)
    m.eval()

    export_small_cnn(ckpt, onnx_out, opset=17, temperature=T)
    ort_clf = OnnxAcousticClassifier(onnx_out, verify_sha256=True)

    x = np.random.default_rng(11).standard_normal((3, 64, 87)).astype(np.float32)
    with torch.no_grad():
        pt_logits, _ = m(torch.from_numpy(x))
        pt_probs = torch.softmax(pt_logits / T, dim=1).numpy()
    ort_probs = ort_clf.predict_proba_logmel(x)
    assert float(np.max(np.abs(pt_probs - ort_probs))) < 1e-4


# --------------------------------------------------------- 7. Demo Data Sync Integrity
def test_sync_demo_data_and_check(tmp_path):
    from scripts.sync_demo_data import main as sync_main

    out = str(tmp_path / "demo-data")
    assert sync_main(["--out", out]) == 0
    assert sync_main(["--out", out, "--check"]) == 0

    bench = json.load(open(os.path.join(out, "benchmarks.json"), encoding="utf-8"))
    assert "perch_benchmark" in bench and bench["perch_benchmark"]["status"] == "ok"
    assert "onnx_benchmark" in bench and "batch_1" in bench["onnx_benchmark"]["batches"]

    refs = json.load(open(os.path.join(out, "references.json"), encoding="utf-8"))
    assert len(refs["references"]) >= 53

    basins = json.load(open(os.path.join(out, "cetacean_basins.json"), encoding="utf-8"))
    assert len(basins["basins"]) == 7
