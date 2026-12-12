"""Whistle-contour extraction (Pillar 5): track the dominant tonal ridge.

STFT peak-picking per frame inside a search band, median-smoothed, with
unvoiced frames (peak too weak vs frame max / flat) dropped. Returns a
down-sampled (time_s, freq_hz) contour plus summary telemetry.
"""
from __future__ import annotations
import numpy as np

def extract_whistle_contour(y: np.ndarray, sr: int, fmin_hz: float = 500.0,
                            fmax_hz: float | None = None, n_fft: int = 2048,
                            hop: int = 512, max_points: int = 200) -> dict:
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    y = np.where(np.isfinite(y), y, 0.0)
    if len(y) < 256 or sr <= 0:
        return {"points": [], "n_points": 0, "f0_median_hz": None, "f_min_hz": None,
                "f_max_hz": None, "duration_s": 0.0, "sweep_hz": 0.0}
    if fmax_hz is None:
        fmax_hz = sr / 2.0
    fmax_hz = min(float(fmax_hz), sr / 2.0)
    fmin_hz = max(0.0, min(float(fmin_hz), fmax_hz - 1.0))
    from feature_extraction.features import stft_mag
    mag = stft_mag(y, n_fft=min(n_fft, len(y)), hop=hop)
    if mag.size == 0 or mag.shape[1] == 0:
        return {"points": [], "n_points": 0, "f0_median_hz": None, "f_min_hz": None,
                "f_max_hz": None, "duration_s": 0.0, "sweep_hz": 0.0}
    freqs = np.fft.rfftfreq(mag.shape[0] * 2 - 2, 1.0 / sr)[:mag.shape[0]]
    # stft_mag may clamp nperseg; rebuild freq axis from its row count
    if len(freqs) != mag.shape[0]:
        freqs = np.linspace(0, sr / 2, mag.shape[0])
    band = (freqs >= fmin_hz) & (freqs <= fmax_hz)
    idx = np.where(band)[0]
    if len(idx) == 0:
        idx = np.arange(mag.shape[0])
    sub = mag[idx, :]
    peak_bin = idx[np.argmax(sub, axis=0)]
    peak_val = np.max(sub, axis=0)
    frame_max = np.max(mag, axis=0) + 1e-12
    # voiced: ridge energy within 12 dB of frame max
    voiced = (20 * np.log10(peak_val + 1e-12) - 20 * np.log10(frame_max)) > -12.0
    f_track = freqs[peak_bin].astype(np.float64)
    # median smooth (window 5) over voiced runs, simple global median filter
    sm = f_track.copy()
    for i in range(len(f_track)):
        lo, hi = max(0, i - 2), min(len(f_track), i + 3)
        sm[i] = np.median(f_track[lo:hi])
    f_track = sm
    times = np.arange(mag.shape[1]) * hop / sr
    pts = [(round(float(t), 3), round(float(f), 1)) for t, f, v in zip(times, f_track, voiced) if v]
    if len(pts) > max_points:
        step = int(np.ceil(len(pts) / max_points))
        pts = pts[::step]
    if not pts:
        return {"points": [], "n_points": 0, "f0_median_hz": None, "f_min_hz": None,
                "f_max_hz": None, "duration_s": 0.0, "sweep_hz": 0.0}
    arr = np.array([p[1] for p in pts], dtype=np.float64)
    return {"points": [[t, f] for t, f in pts], "n_points": len(pts),
            "f0_median_hz": round(float(np.median(arr)), 1),
            "f_min_hz": round(float(arr.min()), 1), "f_max_hz": round(float(arr.max()), 1),
            "duration_s": round(float(pts[-1][0] - pts[0][0]), 3),
            "sweep_hz": round(float(arr.max() - arr.min()), 1)}
