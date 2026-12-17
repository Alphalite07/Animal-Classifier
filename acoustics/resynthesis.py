"""Pure-Contour FM Whistle Resynthesis (DELPHINUS v2.0.0).

Reconstructs a phase-continuous, noise-free, timbre-stripped FM sine contour
from tracked whistle (time_s, freq_hz) points via exact cumulative phase
integration:
    phi[n] = phi[n-1] + 2 * pi * F0[n] / f_s

Applies smooth raised-cosine fade-in/out (10 ms, zero boundary clicks) and
peak normalization (<= 0.9), with optional pitch/time perturbation factors for
controlled classifier stress-testing.

MMPA / BIOACOUSTICS ETHICS NOTICE:
For acoustic verification and controlled lab stress-testing only — never
broadcast unpermitted playbacks to wild marine mammals.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

ETHICS_NOTICE = (
    "For acoustic verification and controlled lab stress-testing only -- "
    "never broadcast unpermitted playbacks to wild marine mammals."
)


def resynthesize_contour(
    contour_pts: Sequence[Sequence[float]],
    sr: int = 48000,
    *,
    pitch_scale: float = 1.0,
    time_scale: float = 1.0,
    fade_ms: float = 10.0,
    peak_amp: float = 0.85,
) -> tuple[np.ndarray, dict]:
    """Synthesize a phase-continuous pure FM contour waveform from (time_s, freq_hz) points."""
    if sr <= 0:
        raise ValueError(f"sr must be > 0 (got {sr})")
    if pitch_scale <= 0 or time_scale <= 0:
        raise ValueError("pitch_scale and time_scale must be > 0")
    amp = float(np.clip(peak_amp, 0.05, 0.90))

    arr = np.asarray(contour_pts, dtype=np.float64)
    if arr.size == 0 or arr.ndim != 2 or arr.shape[1] < 2:
        return np.zeros(0, dtype=np.float32), {
            "sample_rate": int(sr),
            "duration_s": 0.0,
            "n_samples": 0,
            "ethics_notice": ETHICS_NOTICE,
        }

    # Sort by time, keep finite positive frequencies below Nyquist
    order = np.argsort(arr[:, 0])
    times = arr[order, 0]
    freqs = arr[order, 1] * float(pitch_scale)
    valid = np.isfinite(times) & np.isfinite(freqs) & (freqs > 0.0)
    times = times[valid]
    freqs = np.clip(freqs[valid], 50.0, sr * 0.49)

    if len(times) < 2:
        # Single point: synthesize a short 0.15 s pure tone at that frequency
        f_const = float(freqs[0]) if len(freqs) == 1 else 8000.0
        dur_s = 0.15 * float(time_scale)
        n = max(16, int(round(dur_s * sr)))
        f_inst = np.full(n, f_const, dtype=np.float64)
    else:
        t0 = float(times[0])
        rel_t = (times - t0) * float(time_scale)
        dur_s = max(0.05, float(rel_t[-1]))
        n = max(16, int(round(dur_s * sr)))
        t_grid = np.linspace(0.0, dur_s, n, dtype=np.float64)
        f_inst = np.interp(t_grid, rel_t, freqs)

    # Exact cumulative phase integration: phi[n] = phi[n-1] + 2*pi*F0[n]/fs
    dphi = (2.0 * np.pi * f_inst) / float(sr)
    phi = np.cumsum(dphi)
    y = np.sin(phi).astype(np.float64)

    # Raised-cosine fade-in/out (default 10 ms) to guarantee zero boundary clicks
    fade_n = min(int(round((fade_ms / 1000.0) * sr)), n // 2)
    if fade_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n)))
        y[:fade_n] *= ramp
        y[-fade_n:] *= ramp[::-1]

    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0:
        y = (y / peak) * amp
    y32 = np.clip(y, -0.90, 0.90).astype(np.float32)

    meta = {
        "sample_rate": int(sr),
        "duration_s": round(len(y32) / sr, 4),
        "n_samples": int(len(y32)),
        "f_min_hz": round(float(np.min(f_inst)), 1),
        "f_max_hz": round(float(np.max(f_inst)), 1),
        "pitch_scale": float(pitch_scale),
        "time_scale": float(time_scale),
        "ethics_notice": ETHICS_NOTICE,
    }
    return y32, meta
