"""Feature extraction: log-mel spectrogram (primary DL input) + hand-crafted
vector (sklearn baseline, embedding search, explainability UI).

Implemented with scipy to avoid resampler/numba fragility across Python
versions; librosa is used opportunistically in the UI for display."""
from __future__ import annotations
import numpy as np


def stft_mag(y: np.ndarray, n_fft: int = 1024, hop: int = 512) -> np.ndarray:
    """STFT magnitude, safe for ultra-short clips and silence.

    nperseg is clamped to the signal length (scipy raises when
    nperseg > len or noverlap >= nperseg); empty input returns a
    single-frame zero matrix instead of crashing."""
    from scipy.signal import stft
    y = np.asarray(y, dtype=np.float32)
    if len(y) == 0:
        return np.zeros((n_fft // 2 + 1, 1), dtype=np.float32)
    nperseg = int(min(n_fft, len(y)))
    noverlap = int(min(max(n_fft - hop, 0), max(nperseg - 1, 0)))
    _, _, Z = stft(y, nperseg=nperseg, noverlap=noverlap, boundary=None, padded=False)
    return np.abs(Z).astype(np.float32)


def mel_filterbank(sr: int, n_fft: int, n_mels: int = 64, fmin: float = 50.0) -> np.ndarray:
    def hz2mel(f): return 2595 * np.log10(1 + f / 700.0)
    def mel2hz(m): return 700 * (10 ** (m / 2595.0) - 1)
    mel_pts = np.linspace(hz2mel(fmin), hz2mel(sr / 2), n_mels + 2)
    hz_pts = mel2hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        for j in range(l, c):
            if c > l: fb[i, j] = (j - l) / (c - l)
        for j in range(c, r):
            if r > c: fb[i, j] = (r - j) / (r - c)
    return fb


def mel_power(y: np.ndarray, sr: int = 22050, n_mels: int = 64, n_fft: int = 1024, hop: int = 512) -> np.ndarray:
    mag = stft_mag(y, n_fft, hop)
    fb = mel_filterbank(sr, n_fft, n_mels)
    return (fb @ (mag ** 2)).astype(np.float32)


def pcen(mel: np.ndarray, alpha: float = 0.98, delta: float = 2.0, r: float = 0.5,
         eps: float = 1e-6) -> np.ndarray:
    """Per-Channel Energy Normalisation (PCEN), after Wang et al. 2017.
    Olcay et al. (JASA 2025, doi:10.1121/10.0036498) report mel+PCEN gives the
    best cross-site generalisation for delphinid tonal/click classification
    and a shallow CNN with MS-PCEN beat ResNet by 12.5% accuracy at small
    training-set sizes *on their data*. PCEN is offered here as an option;
    default pipeline still uses log-mel so existing checkpoints stay valid."""
    mel = np.asarray(mel, dtype=np.float64)
    # causal smoothing per channel (IIR): M_t = (1-s)*M_{t-1} + s*mel_t, s=1/(... ) simplified
    s = 0.04
    smooth = np.empty_like(mel)
    smooth[:, 0] = mel[:, 0]
    for t in range(1, mel.shape[1]):
        smooth[:, t] = (1 - s) * smooth[:, t - 1] + s * mel[:, t]
    out = (mel / (eps + smooth) ** alpha + delta) ** r - delta ** r
    out = out / (out.std() + 1e-9)
    return out.astype(np.float32)


def log_mel(y: np.ndarray, sr: int = 22050, n_mels: int = 64, n_fft: int = 1024, hop: int = 512,
            mode: str = "log") -> np.ndarray:
    """(n_mels, time) log-mel (default) or PCEN-normalised mel."""
    mel = mel_power(y, sr, n_mels, n_fft, hop)
    if mode == "pcen":
        return pcen(mel)
    lm = np.log(mel + 1e-8).astype(np.float32)
    lm = (lm - lm.mean()) / (lm.std() + 1e-8)
    return lm


def spectral_stats(y: np.ndarray, sr: int = 22050, n_fft: int = 1024, hop: int = 512) -> dict:
    mag = stft_mag(y, n_fft, hop)
    power = mag ** 2 + 1e-12
    freqs = np.linspace(0, sr / 2, mag.shape[0])[:, None]
    centroid = (freqs * power).sum(0) / power.sum(0)
    bandwidth = np.sqrt((((freqs - centroid[None, :]) ** 2) * power).sum(0) / power.sum(0))
    flatness = np.exp(np.log(power).mean(0)) / power.mean(0)
    zcr_frames = []
    frame = hop
    for i in range(0, max(0, len(y) - frame), frame):
        seg = y[i:i + frame]
        zcr_frames.append(((seg[:-1] * seg[1:]) < 0).mean())
    rolloff = []
    cum = np.cumsum(power, axis=0)
    for t in range(power.shape[1]):
        idx = np.searchsorted(cum[:, t], 0.85 * cum[-1, t])
        rolloff.append(freqs[min(idx, mag.shape[0] - 1), 0])
    return {
        "centroid_mean": float(centroid.mean()), "centroid_std": float(centroid.std()),
        "bandwidth_mean": float(bandwidth.mean()), "bandwidth_std": float(bandwidth.std()),
        "flatness_mean": float(flatness.mean()), "flatness_std": float(flatness.std()),
        "rolloff85_mean": float(np.mean(rolloff)),
        "zcr_mean": float(np.mean(zcr_frames)) if zcr_frames else 0.0,
        "rms": float(np.sqrt(np.mean(y ** 2))),
        "peak_freq_hz": float(freqs[np.argmax(power.mean(1)), 0]),
        "energy_cv": float(power.sum(0).std() / (power.sum(0).mean() + 1e-12)),
    }


def mfcc_mean_std(y: np.ndarray, sr: int = 22050, n_mfcc: int = 20, n_mels: int = 64,
                  n_fft: int = 1024, hop: int = 512) -> np.ndarray:
    lm = log_mel(y, sr, n_mels, n_fft, hop)
    # DCT-II over mel axis (orthonormal-ish scaling is irrelevant for a baseline)
    n = n_mels
    k = np.arange(n_mfcc)[:, None]
    nn = np.arange(n)[None, :]
    basis = np.cos(np.pi * k * (nn + 0.5) / n).astype(np.float32)
    mf = basis @ lm
    return np.concatenate([mf.mean(1), mf.std(1)])


STAT_KEYS = ["centroid_mean","centroid_std","bandwidth_mean","bandwidth_std","flatness_mean",
             "flatness_std","rolloff85_mean","zcr_mean","rms","peak_freq_hz","energy_cv"]


def feature_vector(y: np.ndarray, sr: int = 22050, n_mels: int = 64, n_fft: int = 1024, hop: int = 512) -> np.ndarray:
    """Flat vector for sklearn baseline + embedding search: mel mean/std (128),
    MFCC mean/std (40), spectral stats (11) = 179 dims."""
    lm = log_mel(y, sr, n_mels, n_fft, hop)
    stats = spectral_stats(y, sr, n_fft, hop)
    mf = mfcc_mean_std(y, sr, 20, n_mels, n_fft, hop)
    vec = np.concatenate([
        lm.mean(1), lm.std(1),
        np.array([stats[k] for k in STAT_KEYS], dtype=np.float32) / 1000.0,
        mf,
    ]).astype(np.float32)
    return vec


def embedding_from_waveform(y: np.ndarray, sr: int = 22050) -> np.ndarray:
    """L2-normalised search embedding. In production swap this for a fine-tuned
    CNN penultimate layer or CLAP audio encoder (see models/pretrained.py);
    the interface (waveform -> unit vector) stays identical."""
    v = feature_vector(y, sr)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v
