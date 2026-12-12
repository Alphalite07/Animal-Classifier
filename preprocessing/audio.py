"""Reproducible underwater audio preprocessing.

Every operation is a pure function of (waveform, sample_rate, config) so a
run can be reproduced exactly from configs/default.json. Originals are never
modified in place; callers keep the source waveform separately.
"""
from __future__ import annotations
import numpy as np


def to_mono(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:  # (channels, samples) librosa convention
        y = y.mean(axis=0)
    return y.reshape(-1).astype(np.float32)


def resample(y: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """FFT-based resampling (scipy) — avoids heavy librosa resampler dependency."""
    if sr == target_sr:
        return y.astype(np.float32)
    from scipy.signal import resample as fft_resample
    n = int(round(len(y) * target_sr / sr))
    return fft_resample(y, n).astype(np.float32)


def bandpass(y: np.ndarray, sr: int, lo: float = 100.0, hi: float = 10000.0) -> np.ndarray:
    """4th-order Butterworth band-pass. Justified for dolphin work: removes
    low-frequency flow/vessel rumble below ~100 Hz and stabilises HF noise.
    NOTE: echolocation clicks carry energy above 100 kHz in some species;
    for click-focused work raise `hi` toward Nyquist instead of using 10 kHz."""
    from scipy.signal import butter, sosfiltfilt
    hi = min(hi, sr / 2 - 10)
    if hi <= lo or len(y) < 64:  # sosfiltfilt needs length > padlen; tiny clips pass through
        return y
    sos = butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def rms_normalize(y: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    if rms < 1e-9:
        return y
    return (y * (target_rms / rms)).astype(np.float32)


def spectral_subtraction_denoise(y: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 512) -> np.ndarray:
    """Lightweight denoiser: estimate noise from the quietest 10% of frames
    and subtract a conservative fraction. Kept intentionally simple and
    documented; for production use a validated library (noisereduce)."""
    from scipy.signal import stft, istft
    f, t, Z = stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(Z)
    frame_rms = np.sqrt((mag ** 2).mean(axis=0) + 1e-12)
    k = max(1, int(0.1 * len(frame_rms)))
    noise = np.percentile(mag, 10, axis=1, keepdims=True)
    gain = np.maximum(0.15, 1.0 - 0.7 * (noise / (mag + 1e-9)))
    _, x = istft(Z, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    x = x[: len(y)]
    if len(x) < len(y):
        x = np.pad(x, (0, len(y) - len(x)))
    return x.astype(np.float32)


def vad_mask(y: np.ndarray, sr: int, frame_ms: float = 20.0, thresh_db: float = -35.0) -> np.ndarray:
    """Energy-based voice-activity detector adapted to underwater signals:
    frames within `thresh_db` of the peak frame RMS are considered active."""
    frame = max(1, int(sr * frame_ms / 1000))
    n = len(y) // frame
    if n == 0:
        return np.array([True])
    rms = np.sqrt((y[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-12) + 1e-12)
    return db > thresh_db


def fixed_duration_segments(y: np.ndarray, sr: int, duration_sec: float = 2.0,
                            target_sr: int = 22050) -> np.ndarray:
    """Centre-crop or tile-pad to a fixed number of samples."""
    n = int(duration_sec * target_sr)
    if len(y) >= n:
        start = (len(y) - n) // 2
        return y[start:start + n].astype(np.float32)
    if len(y) == 0:
        return np.zeros(n, dtype=np.float32)
    reps = int(np.ceil(n / max(1, len(y))))
    return np.tile(y, reps)[:n].astype(np.float32)


def preprocess(y: np.ndarray, sr: int, cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or {}
    a = cfg.get("audio", {})
    target_sr = int(a.get("sample_rate", 22050))
    y = to_mono(y)
    if len(y):
        y = (y - float(np.mean(y))).astype(np.float32)  # DC removal (Pillar 4)
    y = resample(y, int(sr), target_sr)
    lo, hi = a.get("bandpass_hz", [100, 10000])
    y = bandpass(y, target_sr, float(lo), float(hi))
    y = rms_normalize(y)
    y = fixed_duration_segments(y, target_sr, float(a.get("duration_sec", 2.0)), target_sr)
    return y
