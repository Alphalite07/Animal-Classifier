"""Unified Multi-Species Cetacean Backbone Interface (DELPHINUS v1.2.0).

Defines `CetaceanBackbone` and concrete adapters for:
  1. `OpenWhistleBinaryBackbone` — Bottlenose Whistle vs. Ocean Noise (ONNX/PyTorch/RF)
  2. `Perch2OnnxProbeBackbone`   — Google Perch 2.0 ONNX 1536-dim embeddings + linear head
  3. `GoogleMultispeciesWhaleBackbone` — `google/multispecies-whale` (5 s @ 24 kHz,
     7 whale species + 5 call types; optional plugin when local weights are supplied)
  4. `CustomMultispeciesBackbone` — User-trained classifier from `Train Model` or local folders
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np

GOOGLE_WHALE_SPECIES = [
    "Orcinus orca",
    "Megaptera novaeangliae",
    "Balaenoptera musculus",
    "Balaenoptera physalus",
    "Balaenoptera brydei",
    "Eubalaena japonica",
    "Eubalaena glacialis",
]
GOOGLE_WHALE_CALL_TYPES = [
    "upcall",
    "gunshot",
    "song",
    "downsweep",
    "pulsed_call",
]


class CetaceanBackbone(ABC):
    """Unified interface for single-species and multi-species cetacean acoustic models."""

    name: str = "base"
    sample_rate: int = 22050
    window_s: float = 2.0
    classes: list[str] = []

    @abstractmethod
    def available(self) -> bool:
        """Return True if runtime dependencies/weights are ready locally."""

    @abstractmethod
    def load(self) -> bool:
        """Load underlying model weights into memory."""

    @abstractmethod
    def embed(self, waveforms: Sequence[np.ndarray], native_sr: int) -> np.ndarray:
        """Return L2-normalizable (N, D) float32 embeddings."""

    @abstractmethod
    def predict_proba(self, waveforms: Sequence[np.ndarray], native_sr: int) -> np.ndarray:
        """Return (N, C) class probability matrix aligned with `self.classes`."""

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sample_rate": self.sample_rate,
            "window_s": self.window_s,
            "classes": list(self.classes),
            "available": self.available(),
        }


class OpenWhistleBinaryBackbone(CetaceanBackbone):
    """Bottlenose Whistle vs. Ocean Noise backbone (prefers ONNX, falls back to RF)."""

    name = "openwhistle_binary"
    sample_rate = 22050
    window_s = 2.0
    classes = ["whistle", "click", "burst_pulse", "ambient_noise"]

    def __init__(self, onnx_path: str | None = None) -> None:
        self._onnx_path = onnx_path
        self._onnx_clf: Any = None
        self._rf_clf: Any = None

    def available(self) -> bool:
        return True

    def load(self) -> bool:
        from models.onnx_runtime import OnnxAcousticClassifier, find_default_onnx, onnx_available

        path = self._onnx_path or find_default_onnx()
        if onnx_available() and path and os.path.isfile(path):
            self._onnx_clf = OnnxAcousticClassifier(path)
            self.classes = list(self._onnx_clf.classes_)
            return True
        from models.beginner_model import SimpleDolphinClassifier

        self._rf_clf = SimpleDolphinClassifier()
        self._rf_clf.fit_builtin_samples()
        self.classes = list(self._rf_clf.classes_)
        return True

    def embed(self, waveforms: Sequence[np.ndarray], native_sr: int) -> np.ndarray:
        from feature_extraction.features import embedding_from_waveform, log_mel
        from models.beginner_model import _resample_to_22050

        if self._onnx_clf is None and self._rf_clf is None:
            self.load()
        rows = []
        for w in waveforms:
            y = _resample_to_22050(np.asarray(w, dtype=np.float32), native_sr)
            if self._onnx_clf is not None:
                _, emb = self._onnx_clf.predict_logmel(log_mel(y, self.sample_rate))
                rows.append(emb[0] if emb is not None else embedding_from_waveform(y, self.sample_rate))
            else:
                rows.append(embedding_from_waveform(y, self.sample_rate))
        return np.stack(rows, axis=0).astype(np.float32) if rows else np.zeros((0, 1), dtype=np.float32)

    def predict_proba(self, waveforms: Sequence[np.ndarray], native_sr: int) -> np.ndarray:
        from feature_extraction.features import feature_vector, log_mel
        from models.beginner_model import _resample_to_22050

        if self._onnx_clf is None and self._rf_clf is None:
            self.load()
        rows = []
        for w in waveforms:
            y = _resample_to_22050(np.asarray(w, dtype=np.float32), native_sr)
            if self._onnx_clf is not None:
                rows.append(self._onnx_clf.predict_proba_logmel(log_mel(y, self.sample_rate))[0])
            else:
                rows.append(self._rf_clf._clf.predict_proba([feature_vector(y, self.sample_rate)])[0])
        return np.stack(rows, axis=0).astype(np.float32) if rows else np.zeros((0, len(self.classes)), dtype=np.float32)


class Perch2OnnxProbeBackbone(CetaceanBackbone):
    """Google Perch 2.0 ONNX 1536-dim frozen backbone + optional multi-species linear head."""

    name = "perch_2_onnx_probe"
    sample_rate = 32000
    window_s = 5.0

    def __init__(
        self,
        model_path: str | None = None,
        *,
        time_expand: float = 1.0,
        session: Any = None,
    ) -> None:
        from models.perch_onnx import Perch2OnnxExtractor

        self.extractor = Perch2OnnxExtractor(model_path=model_path, session=session)
        self.time_expand = float(time_expand)
        self._head: Any = None
        self.classes = []

    def available(self) -> bool:
        if self.extractor.session is not None:
            return True
        try:
            self.extractor.resolve_weights(allow_download=False)
            return True
        except Exception:
            return False

    def load(self, *, allow_download: bool = True) -> bool:
        return self.extractor.load(allow_download=allow_download)

    def fit_linear_head(
        self,
        waveforms: Sequence[np.ndarray],
        labels: Sequence[str],
        native_sr: int,
    ) -> dict[str, Any]:
        """Train a regularized linear probe on frozen 1536-dim Perch 2.0 embeddings."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        emb = self.embed(waveforms, native_sr)
        uniq = sorted(set(labels))
        y = np.array([uniq.index(lbl) for lbl in labels], dtype=int)
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        )
        clf.fit(emb, y)
        self._head = clf
        self.classes = uniq
        return {"classes": uniq, "n_samples": len(labels), "emb_dim": int(emb.shape[1])}

    def embed(self, waveforms: Sequence[np.ndarray], native_sr: int) -> np.ndarray:
        return self.extractor.embed(waveforms, native_sr, time_expand=self.time_expand)

    def load_bundled_openwhistle_head(self) -> bool:
        """Load the shipped SHA-256 verified OpenWhistle Perch 2.0 linear probe head (0.865 bal-acc)."""
        from models.registry import PERCH_HEAD_PATH, PerchOpenWhistleHead

        if os.path.isfile(PERCH_HEAD_PATH):
            self._head = PerchOpenWhistleHead(PERCH_HEAD_PATH, verify_sha256=True)
            self.classes = list(self._head.classes_)
            return True
        return False

    def predict_proba(self, waveforms: Sequence[np.ndarray], native_sr: int) -> np.ndarray:
        if self._head is None and not self.load_bundled_openwhistle_head():
            raise RuntimeError("Perch2OnnxProbeBackbone linear head is not fitted yet — call fit_linear_head() first.")
        emb = self.embed(waveforms, native_sr)
        return self._head.predict_proba(emb).astype(np.float32)


class GoogleMultispeciesWhaleBackbone(CetaceanBackbone):
    """Optional adapter for Google Multispecies Whale (`google/multispecies-whale`, 5 s @ 24 kHz).

    Supports 7 whale species + 5 call types when local ONNX weights are supplied
    via `model_path` or `DELPHINUS_WHALE_MODEL_PATH`.
    """

    name = "google_multispecies_whale"
    sample_rate = 24000
    window_s = 5.0
    classes = list(GOOGLE_WHALE_SPECIES)
    call_types = list(GOOGLE_WHALE_CALL_TYPES)

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path or os.environ.get("DELPHINUS_WHALE_MODEL_PATH")
        self._session: Any = None

    def available(self) -> bool:
        return bool(self.model_path and os.path.isfile(self.model_path))

    def load(self) -> bool:
        if not self.available():
            return False
        import onnxruntime as ort

        self._session = ort.InferenceSession(
            self.model_path, providers=["CPUExecutionProvider"]
        )
        return True

    def _prepare(self, waveforms: Sequence[np.ndarray], native_sr: int) -> np.ndarray:
        from scipy.signal import resample as fr

        target_n = int(self.sample_rate * self.window_s)
        batch = []
        for w in waveforms:
            a = np.asarray(w, dtype=np.float32).reshape(-1)
            if native_sr != self.sample_rate and len(a) > 0:
                a = fr(a, max(1, int(round(len(a) * self.sample_rate / native_sr)))).astype(np.float32)
            if len(a) < target_n:
                a = np.pad(a, (0, target_n - len(a)))
            else:
                a = a[:target_n]
            batch.append(a)
        return np.stack(batch, axis=0).astype(np.float32)

    def embed(self, waveforms: Sequence[np.ndarray], native_sr: int) -> np.ndarray:
        if self._session is None and not self.load():
            raise FileNotFoundError(
                "Google Multispecies Whale weights not supplied. Download `google/multispecies-whale` "
                "(Apache-2.0) and pass model_path or set DELPHINUS_WHALE_MODEL_PATH."
            )
        x = self._prepare(waveforms, native_sr)
        inp = self._session.get_inputs()[0].name
        outs = self._session.run(None, {inp: x})
        return np.asarray(outs[-1], dtype=np.float32)

    def predict_proba(self, waveforms: Sequence[np.ndarray], native_sr: int) -> np.ndarray:
        if self._session is None and not self.load():
            raise FileNotFoundError(
                "Google Multispecies Whale weights not supplied. Download `google/multispecies-whale` "
                "(Apache-2.0) and pass model_path or set DELPHINUS_WHALE_MODEL_PATH."
            )
        from models.onnx_runtime import softmax_np

        x = self._prepare(waveforms, native_sr)
        inp = self._session.get_inputs()[0].name
        outs = self._session.run(None, {inp: x})
        return softmax_np(np.asarray(outs[0], dtype=np.float32))


class CustomMultispeciesBackbone(CetaceanBackbone):
    """Multi-species classifier trained via `Train Model` or local Watkins/DCLDE folders."""

    name = "custom_multispecies"
    sample_rate = 22050
    window_s = 2.0

    def __init__(self, data_dir: str | None = None) -> None:
        self.data_dir = data_dir
        self._clf: Any = None
        self.classes = []

    def available(self) -> bool:
        return bool(self.data_dir and os.path.isdir(self.data_dir)) or self._clf is not None

    def load(self) -> bool:
        from models.beginner_model import SimpleDolphinClassifier

        clf = SimpleDolphinClassifier()
        if self.data_dir and os.path.isdir(self.data_dir):
            clf.fit(self.data_dir)
        else:
            clf.fit_builtin_samples()
        self._clf = clf
        self.classes = list(clf.classes_)
        return True

    def embed(self, waveforms: Sequence[np.ndarray], native_sr: int) -> np.ndarray:
        from feature_extraction.features import embedding_from_waveform
        from models.beginner_model import _resample_to_22050

        rows = [
            embedding_from_waveform(_resample_to_22050(np.asarray(w, dtype=np.float32), native_sr), self.sample_rate)
            for w in waveforms
        ]
        return np.stack(rows, axis=0).astype(np.float32) if rows else np.zeros((0, 1), dtype=np.float32)

    def predict_proba(self, waveforms: Sequence[np.ndarray], native_sr: int) -> np.ndarray:
        from feature_extraction.features import feature_vector
        from models.beginner_model import _resample_to_22050

        if self._clf is None:
            self.load()
        rows = [
            self._clf._clf.predict_proba(
                [feature_vector(_resample_to_22050(np.asarray(w, dtype=np.float32), native_sr), self.sample_rate)]
            )[0]
            for w in waveforms
        ]
        return np.stack(rows, axis=0).astype(np.float32) if rows else np.zeros((0, len(self.classes)), dtype=np.float32)


def list_backbones() -> list[dict[str, Any]]:
    """Return metadata & local availability for all registered cetacean backbones."""
    instances: list[CetaceanBackbone] = [
        OpenWhistleBinaryBackbone(),
        Perch2OnnxProbeBackbone(),
        GoogleMultispeciesWhaleBackbone(),
        CustomMultispeciesBackbone(),
    ]
    return [b.info() for b in instances]


def get_backbone(kind: str, **kwargs: Any) -> CetaceanBackbone:
    mapping = {
        "openwhistle_binary": OpenWhistleBinaryBackbone,
        "perch_2_onnx_probe": Perch2OnnxProbeBackbone,
        "google_multispecies_whale": GoogleMultispeciesWhaleBackbone,
        "custom_multispecies": CustomMultispeciesBackbone,
    }
    cls = mapping.get(kind)
    if cls is None:
        raise ValueError(f"Unknown cetacean backbone {kind!r}; valid options: {sorted(mapping)}")
    return cls(**kwargs)
