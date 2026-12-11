"""Optional FastAPI service mirroring the UI logic (classify + search).
Run: uvicorn api.main:app --port 8000  (requires fastapi; see requirements.txt)"""
from __future__ import annotations
import io, os, sys
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:
    from fastapi import FastAPI, UploadFile
except Exception as e:  # pragma: no cover
    raise SystemExit(f"fastapi not installed: {e}")

from datasets.synthetic import CLASSES
from feature_extraction.features import embedding_from_waveform, feature_vector
from preprocessing.audio import preprocess
from search_engine.index import AcousticIndex

app = FastAPI(title="Dolphin Acoustic Intelligence API")
SR = 22050
_index: AcousticIndex | None = None


def get_index():
    global _index
    if _index is None:
        from datasets.synthetic import build_dataset
        X, y, _ = build_dataset(40, seed=7)
        E = np.stack([embedding_from_waveform(x, SR) for x in X])
        _index = AcousticIndex().build(E, [{"label": CLASSES[int(t)], "source": "simulated_benchmark"} for t in y])
    return _index


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASSES, "database": "simulated_benchmark (demo)"}


@app.post("/search")
async def search(file: UploadFile, top_k: int = 10):
    data, sr = sf.read(io.BytesIO(await file.read()))
    if data.ndim > 1:
        data = data.mean(1)
    from scipy.signal import resample as fr
    wave = fr(data.astype(np.float32), int(len(data) * SR / sr)) if sr != SR else data.astype(np.float32)
    wave = preprocess(wave, SR)
    emb = embedding_from_waveform(wave, SR)
    return {"results": get_index().search(emb, top_k=top_k)}
