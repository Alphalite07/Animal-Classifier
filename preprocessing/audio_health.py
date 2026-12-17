"""Audio-health diagnostics (Pillar 4): SNR, clipping, DC, flatness, bandwidth.

Pure numpy/scipy functions over a waveform; safe on silence/empty input.
"""
from __future__ import annotations
import numpy as np

def remove_dc(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if len(y) == 0:
        return y
    return (y - float(np.mean(y))).astype(np.float32)

def _spectral_flatness(mag: np.ndarray) -> float:
    p = np.asarray(mag, dtype=np.float64)
    p = p[p > 0]
    if len(p) == 0:
        return 1.0
    return float(np.exp(np.mean(np.log(p))) / (np.mean(p) + 1e-12))

def analyze_audio_health(y: np.ndarray, sr: int) -> dict:
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    y = np.where(np.isfinite(y), y, 0.0)
    if len(y) == 0 or sr <= 0:
        return {"sample_rate": int(sr), "nyquist_hz": int(sr // 2), "duration_s": 0.0,
                "rms": 0.0, "peak": 0.0, "dc_offset": 0.0, "clipping_pct": 0.0,
                "snr_db": 0.0, "spectral_flatness": 1.0, "bandwidth_hz": 0.0,
                "warnings": ["empty audio"], "ok": False}
    peak = float(np.max(np.abs(y)))
    dc = float(np.mean(y))
    clipping_pct = float(np.mean(np.abs(y) >= 0.999) * 100.0)
    # Remove DC offset before AC RMS, SNR, and spectral diagnostics so DC never
    # biases the noise floor or inflates bin-0 energy.
    y_ac = remove_dc(y)
    rms = float(np.sqrt(np.mean(y_ac ** 2) + 1e-12))
    # SNR: loudest decile frames vs quietest decile frames (robust ambient estimate)
    frame = max(1, int(sr * 0.05))
    n = len(y_ac) // frame
    if n >= 4:
        fr = np.sqrt((y_ac[:n * frame].reshape(n, frame).astype(np.float64) ** 2).mean(axis=1) + 1e-12)
        noise = float(np.percentile(fr, 10))
        signal = float(np.percentile(fr, 90))
        snr_db = float(20 * np.log10((signal + 1e-12) / (noise + 1e-12)))
    else:
        snr_db = 0.0
    try:
        from feature_extraction.features import stft_mag
        mag = stft_mag(y_ac, n_fft=min(1024, max(64, len(y_ac))), hop=512)
        flat = _spectral_flatness(mag.mean(axis=1)) if mag.size else 1.0
        freqs = np.linspace(0, sr / 2, mag.shape[0])
        power = (mag.mean(axis=1) ** 2)
        total = power.sum() + 1e-12
        cum = np.cumsum(power) / total
        lo = float(freqs[np.searchsorted(cum, 0.05)]) if len(freqs) else 0.0
        hi = float(freqs[np.searchsorted(cum, 0.95)]) if len(freqs) else 0.0
        bandwidth = max(0.0, hi - lo)
    except Exception:
        flat, bandwidth = 1.0, 0.0
    warnings = []
    if peak > 1.0: warnings.append(f"peak {peak:.2f} exceeds full scale (>1.0) — possible clipping/distortion")
    if clipping_pct > 0.1: warnings.append(f"clipping on {clipping_pct:.1f}% of samples (>=0.999)")
    if abs(dc) > 0.05: warnings.append(f"large DC offset ({dc:+.3f}) — DC removal recommended")
    if rms < 1e-4: warnings.append("near-silent recording (RMS < -80 dBFS)")
    if snr_db < 6: warnings.append(f"low SNR ({snr_db:.1f} dB) — detections may be unreliable")
    if flat > 0.5: warnings.append(f"high spectral flatness ({flat:.2f}) — noise-dominated signal")
    if sr < 32000: warnings.append(f"low sample rate {sr} Hz: Nyquist {sr//2} Hz excludes >{sr//2} Hz click energy")
    return {"sample_rate": int(sr), "nyquist_hz": int(sr // 2), "duration_s": round(len(y) / sr, 3),
            "rms": round(rms, 6), "peak": round(peak, 4), "dc_offset": round(dc, 6),
            "clipping_pct": round(clipping_pct, 3), "snr_db": round(snr_db, 2),
            "spectral_flatness": round(float(flat), 4), "bandwidth_hz": round(float(bandwidth), 1),
            "warnings": warnings, "ok": len(warnings) == 0}
