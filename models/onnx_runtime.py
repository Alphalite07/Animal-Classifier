"""Zero-PyTorch ONNX edge runtime for DELPHINUS (v1.2.0).

Runs exported SmallCNN (FP32 or INT8) models using ONLY `numpy` and
`onnxruntime` — works cleanly even when `torch` is not installed (e.g.
Raspberry Pi / edge PAM nodes).
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import numpy as np

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover
    ort = None  # type: ignore[assignment]

DEFAULT_CLASSES = ["whistle", "click", "burst_pulse", "ambient_noise"]
SR = 22050
WINDOW_S = 2.0
HOP_S = 0.5


def onnx_available() -> bool:
    return ort is not None


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-6)
    z = np.asarray(logits, dtype=np.float64) / t
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def find_default_onnx(root: str | None = None) -> str | None:
    """Locate a local exported SmallCNN ONNX checkpoint if present."""
    base = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(base, "checkpoints", "small_cnn.onnx"),
        os.path.join(base, "checkpoints", "small_cnn_int8.onnx"),
        os.path.join(os.path.expanduser("~"), ".cache", "delphinus", "models", "small_cnn.onnx"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


class OnnxAcousticClassifier:
    """Pure NumPy + ONNX Runtime wrapper for SmallCNN acoustic classification."""

    def __init__(
        self,
        model_path: str,
        meta_path: str | None = None,
        *,
        verify_sha256: bool = False,
        intra_op_num_threads: int | None = None,
    ) -> None:
        if ort is None:
            raise ImportError("onnxruntime is required for OnnxAcousticClassifier")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"ONNX model not found: {model_path}")

        self.model_path = os.path.abspath(model_path)
        self.meta_path = meta_path or f"{self.model_path}.meta.json"
        self.meta: dict[str, Any] = {}
        if os.path.isfile(self.meta_path):
            with open(self.meta_path, encoding="utf-8") as fh:
                self.meta = json.load(fh)

        if verify_sha256 and self.meta.get("sha256"):
            actual = sha256_file(self.model_path)
            if actual != self.meta["sha256"]:
                raise ValueError(
                    f"SHA-256 mismatch for {self.model_path}: expected {self.meta['sha256']}, got {actual}"
                )

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads is not None:
            opts.intra_op_num_threads = int(intra_op_num_threads)

        self.session = ort.InferenceSession(
            self.model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.classes_: list[str] = list(self.meta.get("classes") or DEFAULT_CLASSES)
        self.temperature: float = float(self.meta.get("temperature", 1.0))
        self.n_mels: int = int(self.meta.get("n_mels", 64))
        self.sample_rate: int = int(self.meta.get("sample_rate", SR))
        self.quantized: bool = bool(self.meta.get("quantized", False))

    def predict_logmel(self, log_mel_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Run ONNX inference on (B, n_mels, T) or (n_mels, T) float32 log-mel."""
        x = np.asarray(log_mel_arr, dtype=np.float32)
        if x.ndim == 2:
            x = x[None, :, :]
        outputs = self.session.run(self.output_names, {self.input_name: x})
        logits = np.asarray(outputs[0], dtype=np.float32)
        emb = np.asarray(outputs[1], dtype=np.float32) if len(outputs) > 1 else None
        return logits, emb

    def predict_proba_logmel(self, log_mel_arr: np.ndarray) -> np.ndarray:
        logits, _ = self.predict_logmel(log_mel_arr)
        return softmax_np(logits, temperature=self.temperature)

    def _predict_window(self, y: np.ndarray) -> tuple[str, float, dict[str, float]]:
        """Classify one 2-second waveform at analysis SR (matches SimpleDolphinClassifier)."""
        from feature_extraction.features import log_mel, spectral_stats

        lm = log_mel(y, self.sample_rate, n_mels=self.n_mels)
        probs = self.predict_proba_logmel(lm)[0]
        best = int(np.argmax(probs))
        label = self.classes_[best] if best < len(self.classes_) else str(best)
        stats = spectral_stats(y, self.sample_rate)
        stats["probs"] = {
            (self.classes_[i] if i < len(self.classes_) else str(i)): float(probs[i])
            for i in range(len(probs))
        }
        return label, float(probs[best]), stats

    def predict_file(self, path: str, threshold: float = 0.55) -> list[dict[str, Any]]:
        """Stream a WAV/FLAC file in 10 s blocks and return merged event detections."""
        import soundfile as sf
        from models.beginner_model import PLAIN_NAMES, _explain, _resample_to_22050
        from preprocessing.audio_health import remove_dc

        events: list[dict[str, Any]] = []
        win = int(WINDOW_S * self.sample_rate)
        hop = int(HOP_S * self.sample_rate)
        buf = np.zeros(0, dtype=np.float32)
        pos = 0.0

        with sf.SoundFile(path) as f:
            sr = int(f.samplerate)
            for block in f.blocks(blocksize=int(10.0 * sr), always_2d=False):
                b = np.asarray(block, dtype=np.float32)
                if b.ndim > 1:
                    b = b.mean(axis=1)
                b = np.where(np.isfinite(b), b, 0.0)
                b = remove_dc(np.clip(b, -1.0, 1.0))
                b22 = _resample_to_22050(b, sr) if sr != self.sample_rate else b
                buf = np.concatenate([buf, b22])
                while len(buf) >= win:
                    label, conf, stats = self._predict_window(buf[:win])
                    if conf >= threshold:
                        ev = {
                            "start_s": round(pos, 2),
                            "end_s": round(pos + WINDOW_S, 2),
                            "label": label,
                            "what": PLAIN_NAMES.get(label, label),
                            "confidence": round(conf, 3),
                            "confidence_pct": int(round(conf * 100)),
                            "peak_freq_hz": round(float(stats.get("peak_freq_hz", 0.0)), 1),
                            "explanation": _explain(label, stats.get("probs", {}), stats),
                            "probs": stats.get("probs", {}),
                        }
                        if (
                            events
                            and events[-1]["label"] == label
                            and ev["start_s"] - events[-1]["end_s"] <= 0.5
                        ):
                            events[-1]["end_s"] = ev["end_s"]
                            events[-1]["confidence_pct"] = max(
                                events[-1]["confidence_pct"], ev["confidence_pct"]
                            )
                            events[-1]["confidence"] = max(
                                events[-1]["confidence"], ev["confidence"]
                            )
                        else:
                            events.append(ev)
                    buf = buf[hop:]
                    pos += HOP_S

        # Short file (< 1 window): score padded clip once so short files still emit events
        if pos == 0.0 and len(buf) > 0:
            padded = np.pad(buf, (0, max(0, win - len(buf))))
            label, conf, stats = self._predict_window(padded[:win])
            if conf >= threshold:
                events.append({
                    "start_s": 0.0,
                    "end_s": round(len(buf) / self.sample_rate, 2),
                    "label": label,
                    "what": PLAIN_NAMES.get(label, label),
                    "confidence": round(conf, 3),
                    "confidence_pct": int(round(conf * 100)),
                    "peak_freq_hz": round(float(stats.get("peak_freq_hz", 0.0)), 1),
                    "explanation": _explain(label, stats.get("probs", {}), stats),
                    "probs": stats.get("probs", {}),
                })
        return events
