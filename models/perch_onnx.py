"""Google Perch 2.0 ONNX bioacoustic embedding extractor (DELPHINUS v1.2.0).

Uses the Apache-2.0 ONNX release `justinchuby/Perch-onnx` (`perch_v2_no_dft.onnx`
or `perch_v2.onnx`):
  - Input:  `inputs: float32[batch, 160000]` (5.0 s @ 32 kHz)
  - Output: `embedding: float32[batch, 1536]`, `label: float32[batch, 14795]`

Weights are lazy-downloaded on demand via `huggingface_hub` into
`~/.cache/delphinus/models/` — never imported or downloaded at module import
time or during unit tests unless explicitly invoked.
"""
from __future__ import annotations

import os
import time
from typing import Any, Sequence

import numpy as np

HF_REPO_ID = "justinchuby/Perch-onnx"
DEFAULT_FILENAME = "perch_v2_no_dft.onnx"
FALLBACK_FILENAME = "perch_v2.onnx"
SAMPLE_RATE = 32000
WINDOW_S = 5.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_S)  # 160_000
EMBEDDING_DIM = 1536
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "delphinus", "models")


def default_cache_path(filename: str = DEFAULT_FILENAME) -> str:
    return os.path.join(CACHE_DIR, filename)


def prepare_perch_waveform(
    y: np.ndarray,
    native_sr: int,
    *,
    time_expand: float = 1.0,
) -> np.ndarray:
    """Resample one waveform to 32 kHz and pad/center-crop to 160,000 samples (5.0 s).

    When `time_expand > 1.0` (e.g. 2.0), the effective input sample rate is
    scaled down (`native_sr / time_expand`) before resampling to 32 kHz,
    shifting ultrasonic vocalizations down into Perch 2.0's 16 kHz Nyquist band.
    """
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    arr = np.where(np.isfinite(arr), arr, 0.0).reshape(-1)
    if len(arr) == 0:
        return np.zeros(WINDOW_SAMPLES, dtype=np.float32)

    eff_sr = float(native_sr) / max(float(time_expand), 1e-3)
    if abs(eff_sr - SAMPLE_RATE) > 1.0:
        from scipy.signal import resample as fr

        n_target = max(1, int(round(len(arr) * (SAMPLE_RATE / eff_sr))))
        arr = fr(arr, n_target).astype(np.float32)

    if len(arr) < WINDOW_SAMPLES:
        out = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        out[: len(arr)] = arr
        return out
    if len(arr) > WINDOW_SAMPLES:
        start = (len(arr) - WINDOW_SAMPLES) // 2
        return arr[start : start + WINDOW_SAMPLES].astype(np.float32)
    return arr.astype(np.float32)


class Perch2OnnxExtractor:
    """Pure `onnxruntime` wrapper for Google Perch 2.0 bioacoustic embeddings."""

    def __init__(
        self,
        model_path: str | None = None,
        *,
        repo_id: str = HF_REPO_ID,
        filename: str = DEFAULT_FILENAME,
        cache_dir: str = CACHE_DIR,
        session: Any = None,
    ) -> None:
        self.model_path = model_path
        self.repo_id = repo_id
        self.filename = filename
        self.cache_dir = cache_dir
        self.session = session
        self.input_name: str = "inputs"
        self.output_names: list[str] = []
        self.emb_dim: int = EMBEDDING_DIM
        self.latency_per_clip_s: float | None = None
        self.load_error: str | None = None
        if self.session is not None:
            self._bind_io()

    def _bind_io(self) -> None:
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if inputs:
            self.input_name = inputs[0].name
        self.output_names = [o.name for o in outputs]

    def resolve_weights(self, *, allow_download: bool = True) -> str:
        """Locate local Perch 2.0 ONNX weights or lazily download into ~/.cache/delphinus/models/."""
        if self.model_path and os.path.isfile(self.model_path):
            return os.path.abspath(self.model_path)

        for fname in (self.filename, FALLBACK_FILENAME):
            cand = os.path.join(self.cache_dir, fname)
            if os.path.isfile(cand):
                self.model_path = cand
                return cand

        if not allow_download:
            raise FileNotFoundError(
                f"Perch 2.0 ONNX weights not found in {self.cache_dir}. "
                f"Run with allow_download=True or place {self.filename} in {self.cache_dir}."
            )

        try:
            from huggingface_hub import hf_hub_download
        except Exception as e:
            raise ImportError(
                "huggingface_hub is required to download Perch 2.0 ONNX weights "
                f"from {self.repo_id}: {e}"
            ) from e

        os.makedirs(self.cache_dir, exist_ok=True)
        last_err: Exception | None = None
        for fname in (self.filename, FALLBACK_FILENAME):
            try:
                path = hf_hub_download(
                    repo_id=self.repo_id,
                    filename=fname,
                    local_dir=self.cache_dir,
                )
                self.model_path = path
                return path
            except Exception as e:
                last_err = e
        raise RuntimeError(
            f"Unable to download Perch 2.0 ONNX from {self.repo_id} "
            f"(offline or hub unreachable?): {last_err}"
        ) from last_err

    def load(self, *, allow_download: bool = True) -> bool:
        """Instantiate the ONNX Runtime CPU session lazily."""
        if self.session is not None:
            return True
        try:
            import onnxruntime as ort

            path = self.resolve_weights(allow_download=allow_download)
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._bind_io()
            self.load_error = None
            return True
        except Exception as e:
            self.load_error = str(e)
            return False

    def _extract_embedding_from_outputs(self, outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray | None]:
        emb = None
        logits = None
        for name, arr in zip(self.output_names, outputs):
            low = name.lower()
            a = np.asarray(arr, dtype=np.float32)
            if low == "embedding":
                emb = a
            elif emb is None and "emb" in low and a.ndim == 2:
                emb = a
            elif low in ("label", "logits") or (logits is None and ("label" in low or "logit" in low) and a.ndim == 2):
                logits = a
        if emb is None:
            # Fallback by shape: prefer 2D 1536-dim output, otherwise first 2D output
            for arr in outputs:
                a = np.asarray(arr, dtype=np.float32)
                if a.ndim == 2 and a.shape[1] == EMBEDDING_DIM:
                    emb = a
                    break
            if emb is None:
                emb = np.asarray(outputs[0], dtype=np.float32)
        return emb, logits

    def predict_raw(
        self,
        waveforms: Sequence[np.ndarray],
        native_sr: int,
        *,
        batch_size: int = 8,
        time_expand: float = 1.0,
    ) -> dict[str, np.ndarray | None]:
        """Run Perch 2.0 ONNX and return {'embedding': [N, 1536], 'logits': [N, 14795] | None}."""
        if self.session is None and not self.load():
            raise RuntimeError(f"Perch 2.0 ONNX session not loaded: {self.load_error}")

        prepped = [prepare_perch_waveform(w, native_sr, time_expand=time_expand) for w in waveforms]
        if not prepped:
            return {"embedding": np.zeros((0, self.emb_dim), dtype=np.float32), "logits": None}

        emb_chunks: list[np.ndarray] = []
        logit_chunks: list[np.ndarray] = []
        t0 = time.perf_counter()
        bs = max(1, int(batch_size))
        for i in range(0, len(prepped), bs):
            batch = np.stack(prepped[i : i + bs], axis=0).astype(np.float32)
            outputs = self.session.run(self.output_names or None, {self.input_name: batch})
            emb, logits = self._extract_embedding_from_outputs(outputs)
            emb_chunks.append(emb)
            if logits is not None:
                logit_chunks.append(logits)
        elapsed = time.perf_counter() - t0
        self.latency_per_clip_s = round(elapsed / max(1, len(prepped)), 4)

        all_emb = np.concatenate(emb_chunks, axis=0)
        self.emb_dim = int(all_emb.shape[1]) if all_emb.ndim == 2 else EMBEDDING_DIM
        all_logits = np.concatenate(logit_chunks, axis=0) if logit_chunks else None
        return {"embedding": all_emb, "logits": all_logits}

    def embed(
        self,
        waveforms: Sequence[np.ndarray],
        native_sr: int,
        *,
        batch_size: int = 8,
        time_expand: float = 1.0,
    ) -> np.ndarray:
        """Return [N, 1536] float32 Perch 2.0 bioacoustic embeddings."""
        res = self.predict_raw(waveforms, native_sr, batch_size=batch_size, time_expand=time_expand)
        emb = res["embedding"]
        assert emb is not None
        return emb
