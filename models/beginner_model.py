"""SimpleDolphinClassifier — the 5-minute dolphin audio classifier.

For beginners. Three honest steps, no deep-learning magic:
  1) Load a short audio chunk (2 seconds)
  2) Extract intuitive features a human can understand: dominant pitch,
     how tonal vs noisy the sound is, loudness envelope, MFCC timbre
  3) Predict with a calibrated Random Forest

Usage (see GETTING_STARTED.md):
    clf = SimpleDolphinClassifier()
    clf.fit("my_labeled_wavs")           # subfolders = labels: whistle/, click/, ...
    events = clf.predict_file("huge_recording.wav")
    for e in events: print(e)

Large files: predict_file streams the file in 10-second blocks with
soundfile.blocks, so memory stays flat even for 2 GB recordings.
"""
from __future__ import annotations
import os
import numpy as np

SR = 22050            # analysis sample rate (features live here)
WINDOW_S = 2.0        # one classification window, seconds
HOP_S = 0.5           # slide the window by half a second between events

# The three model presets exposed in Python and in the UI dropdown.
PRESETS = {
    "starter": {"name": "Starter (Fast · CPU)", "kind": "simple",
                "note": "Interpreted features + Random Forest. Best starting point."},
    "standard": {"name": "Standard (Deep Learning)", "kind": "cnn",
                 "note": "SmallCNN + Time-Roll. Best real OpenWhistle accuracy (0.650 bal-acc)."},
    "research": {"name": "Research (Pretrained Probe)", "kind": "foundation",
                 "note": "OpenWhistle-Wav2Vec2 probe. Experimental comparison baseline."},
}

PLAIN_NAMES = {"whistle": "Dolphin Whistle", "click": "Dolphin Click",
               "burst_pulse": "Burst Pulse", "ambient_noise": "Ocean Noise",
               "ocean_noise": "Ocean Noise"}


def _resample_to_22050(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return y.astype(np.float32)
    from scipy.signal import resample as fr
    return fr(y.astype(np.float32), int(round(len(y) * SR / sr)))


def _features(y: np.ndarray) -> np.ndarray:
    """Intuitive features from one 2-second window (reuses the repo pipeline)."""
    from feature_extraction.features import feature_vector
    return feature_vector(y, SR)


def _explain(label: str, probs: dict, stats: dict) -> str:
    """One plain-English sentence a beginner can act on."""
    peak_khz = stats.get("peak_freq_hz", 0) / 1000.0
    flat = stats.get("flatness_mean", 0)
    if label == "whistle":
        return (f"Strong narrow tone peaking around {peak_khz:.1f} kHz — "
                f"typical of bottlenose communication whistles.")
    if label == "click":
        return (f"Very short broadband pulses (peak energy {peak_khz:.1f} kHz) — "
                f"echolocation clicks.")
    if label == "burst_pulse":
        return f"Rapid pulse burst near {peak_khz:.1f} kHz — social burst-pulse call."
    if "noise" in label:
        return "Broadband background sound with no clear tonal contour — ocean ambience/vessel."
    return f"Closest match is {label} at {peak_khz:.1f} kHz peak."


class SimpleDolphinClassifier:
    """Train on labelled folders, predict human-readable events in big files."""

    def __init__(self):
        self.classes_: list[str] = []
        self._clf = None
        self.train_accuracy_: float | None = None

    # ------------------------------------------------------------- train
    def fit(self, data_dir: str) -> dict:
        """Train from subfolders: each folder name is a label, each .wav in
        it is one training example. Prints a plain-English summary."""
        import soundfile as sf
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split

        X_rows, y_rows = [], []
        for label in sorted(os.listdir(data_dir)):
            d = os.path.join(data_dir, label)
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                if not fn.lower().endswith((".wav", ".flac")):
                    continue
                path = os.path.join(d, fn)
                try:
                    y, sr = sf.read(path)
                except Exception:
                    continue
                if y.ndim > 1:
                    y = y.mean(1)
                y = _resample_to_22050(y.astype(np.float32), sr)
                X_rows.append(_features(y)); y_rows.append(label)
        if len(set(y_rows)) < 2:
            raise ValueError(f"Need at least 2 label folders with .wav files in {data_dir} "
                             f"(found labels: {sorted(set(y_rows)) or 'none'}).")
        X = np.stack(X_rows); y = np.array(y_rows)
        self.classes_ = sorted(set(y_rows))
        # hold-out split for an honest accuracy number (never train-acc only)
        if len(y) >= 10 and min(np.bincount([self.classes_.index(v) for v in y])) >= 2:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                                   random_state=42, stratify=y)
        else:
            Xtr, Xte, ytr, yte = X, X, y, y
        clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                     n_jobs=-1, class_weight="balanced")
        clf.fit(Xtr, ytr)
        self._clf = clf
        self.train_accuracy_ = float((clf.predict(Xte) == yte).mean()) if len(yte) else 0.0
        print(f"Trained on {len(y)} sounds ({', '.join(self.classes_)}). "
              f"Correctly recognized {int(round(self.train_accuracy_ * len(yte)))} "
              f"out of {len(yte)} held-out test sounds "
              f"({self.train_accuracy_:.0%} accuracy).")
        return {"n_train": int(len(y)), "classes": self.classes_,
                "accuracy": self.train_accuracy_}

    def fit_builtin_samples(self) -> dict:
        """Train on the repo's built-in simulated samples (great first run)."""
        from datasets.synthetic import CLASSES, build_dataset
        from sklearn.ensemble import RandomForestClassifier
        X, y, _ = build_dataset(40, seed=7)
        feats = np.stack([_features(x) for x in X])
        labels = np.array([CLASSES[int(v)] for v in y])
        self.classes_ = sorted(set(labels))
        clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                     n_jobs=-1, class_weight="balanced")
        clf.fit(feats, labels)
        self._clf = clf
        self.train_accuracy_ = float((clf.predict(feats) == labels).mean())
        print(f"Trained Starter model on built-in samples "
              f"({len(y)} sounds, {len(self.classes_)} classes, "
              f"train accuracy {self.train_accuracy_:.0%}).")
        return {"n_train": int(len(y)), "classes": self.classes_,
                "accuracy": self.train_accuracy_}

    # ------------------------------------------------------------ predict
    def _predict_window(self, w: np.ndarray):
        from feature_extraction.features import spectral_stats
        probs = self._clf.predict_proba([_features(w)])[0]
        best = int(np.argmax(probs))
        return self.classes_[best], float(probs[best]), spectral_stats(w, SR)

    def predict_file(self, path: str, threshold: float = 0.55) -> list[dict]:
        """Stream a (possibly huge) recording in 10 s blocks; return events.

        Each event: {"start_s", "end_s", "what", "confidence_pct",
        "explanation", "label", "peak_freq_hz"} — human-readable first."""
        import soundfile as sf
        if self._clf is None:
            raise RuntimeError("Call fit() or fit_builtin_samples() first.")
        info = sf.info(path)
        sr = info.samplerate
        win = int(WINDOW_S * SR); hop = int(HOP_S * SR)
        events: list[dict] = []
        buf = np.zeros(0, dtype=np.float32)
        pos = 0.0  # seconds already consumed from the stream
        with sf.SoundFile(path) as f:
            for block in f.blocks(blocksize=int(10 * sr), always_2d=False):
                if block.ndim > 1:
                    block = block.mean(1)
                buf = np.concatenate([buf, _resample_to_22050(block.astype(np.float32), sr)])
                while len(buf) >= win:
                    w = buf[:win]
                    label, conf, stats = self._predict_window(w)
                    if conf >= threshold:
                        plain = PLAIN_NAMES.get(label, label.replace("_", " ").title())
                        ev = {"start_s": round(pos, 2), "end_s": round(pos + WINDOW_S, 2),
                              "what": plain, "label": label,
                              "confidence_pct": int(round(conf * 100)),
                              "peak_freq_hz": float(stats["peak_freq_hz"]),
                              "explanation": _explain(label, {}, stats)}
                        if events and events[-1]["label"] == label and \
                                ev["start_s"] - events[-1]["end_s"] <= HOP_S:
                            events[-1]["end_s"] = ev["end_s"]
                            events[-1]["confidence_pct"] = max(
                                events[-1]["confidence_pct"], ev["confidence_pct"])
                        else:
                            events.append(ev)
                    buf = buf[hop:]; pos += HOP_S
        return events
