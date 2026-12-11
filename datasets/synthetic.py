"""SIMULATED benchmark data generator — clearly labelled, never real recordings.

Generates physiologically-inspired synthetic dolphin-like signals so the full
pipeline (preprocessing -> features -> training -> evaluation -> search) can
be exercised end-to-end before real data is ingested. Results on this data
measure pipeline correctness ONLY and must never be reported as dolphin
performance. Replace with Watkins/NOAA ingestion (datasets/ingest.py) for
any scientific claim.

Each clip belongs to a "session" (group) so grouped splits can be tested:
sessions differ in noise colour, gain and filter ripple, mimicking different
recording conditions. Overlapping-session leakage is thus detectable.
"""
from __future__ import annotations
import numpy as np

CLASSES = ["whistle", "click", "burst_pulse", "ambient_noise"]


def _noise(rng, n, sr, colour="pink", level=0.08):
    white = rng.standard_normal(n)
    if colour == "pink":
        # 1/f-ish via cumulative filtering in frequency domain
        X = np.fft.rfft(white)
        f = np.fft.rfftfreq(n, 1 / sr); f[0] = 1.0
        X = X / np.sqrt(f)
        x = np.fft.irfft(X, n)
    elif colour == "blue":
        x = np.gradient(white)
    else:
        x = white
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * level
    return x.astype(np.float32)


def _whistle(rng, n, sr):
    t = np.arange(n) / sr
    dur = rng.uniform(0.4, 1.4)
    f0 = rng.uniform(4000, 9000)
    sweep = rng.uniform(-3000, 3000)
    pos = rng.uniform(0.1, 1.0)
    sig = np.zeros(n, dtype=np.float32)
    mask = (t >= pos) & (t <= pos + dur)
    tt = t[mask] - pos
    phase = 2 * np.pi * (f0 * tt + 0.5 * (sweep / dur) * tt ** 2
                         + rng.uniform(-400, 400) * np.sin(2 * np.pi * tt / dur))
    env = np.sin(np.pi * tt / dur) ** 2
    sig[mask] = env * np.sin(phase)
    # occasional second harmonic at low amplitude
    sig[mask] += 0.25 * env * np.sin(2 * phase)
    return sig * rng.uniform(0.5, 1.0)


def _clicks(rng, n, sr):
    sig = np.zeros(n, dtype=np.float32)
    fc = rng.uniform(5000, 9000)  # below Nyquist at 22050 Hz so clicks stay broadband pulses, not tones
    t0 = rng.uniform(0.15, 0.4)
    n_clicks = int(rng.integers(8, 30))
    ici = rng.uniform(0.02, 0.09)
    tt = np.arange(int(0.0008 * sr)) / sr
    for i in range(n_clicks):
        start = int((t0 + i * ici + rng.normal(0, 0.002)) * sr)
        if start < 0 or start + len(tt) >= n:
            continue
        # short broadband pulse: decaying noise burst reads as a click in log-mel
        click = rng.standard_normal(len(tt)) * np.exp(-tt / 0.00012)
        click = click + np.sin(2 * np.pi * fc * tt) * np.exp(-tt / 0.00012)
        sig[start:start + len(tt)] += click * rng.uniform(0.6, 1.0)
    return sig


def _burst_pulse(rng, n, sr):
    sig = np.zeros(n, dtype=np.float32)
    t0 = rng.uniform(0.1, 0.5); dur = rng.uniform(0.2, 0.8)
    rate = rng.uniform(200, 800)  # pulse repetition rate Hz
    fc = rng.uniform(1500, 5000)
    start = int(t0 * sr); end = min(n, int((t0 + dur) * sr))
    tt = np.arange(end - start) / sr
    pulses = (np.sin(2 * np.pi * rate * tt) > 0.55).astype(np.float32)
    carrier = np.sin(2 * np.pi * fc * tt) + 0.4 * rng.standard_normal(len(tt))
    env = np.sin(np.pi * tt / dur) ** 2
    sig[start:end] = pulses * carrier * env
    return sig * rng.uniform(0.4, 0.9)


def _ambient(rng, n, sr):
    # vessel-like low rumble + rain hiss, sometimes a distant tone
    x = _noise(rng, n, sr, "pink", 0.10)
    t = np.arange(n) / sr
    if rng.random() < 0.5:
        x += 0.05 * np.sin(2 * np.pi * rng.uniform(60, 200) * t)
    if rng.random() < 0.4:
        x += _noise(rng, n, sr, "white", 0.05)
    return x.astype(np.float32)


GENERATORS = {"whistle": _whistle, "click": _clicks, "burst_pulse": _burst_pulse, "ambient_noise": _ambient}


def make_clip(label: str, rng: np.random.Generator, sr: int = 22050, duration: float = 2.0,
              session_style: int = 0) -> np.ndarray:
    n = int(sr * duration)
    sig = GENERATORS[label](rng, n, sr)
    colours = ["pink", "white", "blue"]
    noise_level = [0.05, 0.09, 0.13][session_style % 3]
    y = sig + _noise(rng, n, sr, colours[session_style % 3], noise_level)
    # session gain/ripple: mimics different recorders/conditions
    y = y * rng.uniform(0.7, 1.3)
    y = np.clip(y, -1.5, 1.5).astype(np.float32)
    return y


def build_dataset(n_per_class: int = 60, sr: int = 22050, duration: float = 2.0, seed: int = 42):
    """Returns waveforms, labels (int), session groups (int).
    3 sessions per class, session id = class_index*10 + style so grouped
    splits by session are meaningful."""
    rng = np.random.default_rng(seed)
    X, y, groups = [], [], []
    n_sessions = 6  # shared across classes, as in real deployments: one recorder/session yields many classes
    for ci, label in enumerate(CLASSES):
        for session in range(n_sessions):
            for _ in range(max(1, n_per_class // n_sessions)):
                X.append(make_clip(label, rng, sr, duration, session % 3))
                y.append(ci)
                groups.append(session)
    # shuffle deterministically
    perm = rng.permutation(len(X))
    return np.stack(X)[perm], np.array(y)[perm], np.array(groups)[perm]
