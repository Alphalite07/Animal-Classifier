"""DELPHINUS API — streaming-first FastAPI service for hydrophone audio.

Design rule: a 2 GB recording must never be fully in RAM.
- Uploads stream to disk in 4 MB chunks; local files open zero-copy.
- Scans stream 10 s blocks via soundfile.blocks and push progress/events
  over SSE; the full waveform is reduced to ~1,200 min/max overview peaks.
- Spectrograms and playable clips read ONLY the requested time window
  (soundfile seek+read) — the browser never receives the whole file.

Run:  uvicorn api.main:app --port 8000     (or: python run.py)
The compiled React bundle (web/dist) is mounted at "/" when present, so a
single process serves API + UI with no CORS. Legacy /search + /health stay.
"""
from __future__ import annotations
import asyncio, io, json, os, queue as queue_mod, sys, threading, time, uuid
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:
    from fastapi import FastAPI, UploadFile, File, Query, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse, FileResponse, JSONResponse, PlainTextResponse
    from fastapi.staticfiles import StaticFiles
except Exception as e:  # pragma: no cover
    raise SystemExit(f"fastapi not installed: {e}")

from datasets.synthetic import CLASSES
from feature_extraction.features import embedding_from_waveform, feature_vector, log_mel
from models.beginner_model import SimpleDolphinClassifier, PRESETS
from preprocessing.audio import preprocess
from search_engine.index import AcousticIndex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 22050
UPLOAD_DIR = os.path.join(ROOT, "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
CHUNK = 4 * 1024 * 1024          # 4 MB upload chunks
BLOCK_S = 10.0                   # scan block seconds
OVERVIEW_PEAKS = 1200            # overview waveform resolution

app = FastAPI(title="DELPHINUS Acoustic Lab API")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

_store: dict[str, dict] = {}     # audio_id -> {path, info}
_jobs: dict[str, dict] = {}      # job_id -> {queue, status, result}
_index: AcousticIndex | None = None
_starter_clf: SimpleDolphinClassifier | None = None
_lock = threading.Lock()


# ------------------------------------------------------------------ helpers
def _get_starter() -> SimpleDolphinClassifier:
    global _starter_clf
    with _lock:
        if _starter_clf is None or _starter_clf._clf is None:
            _starter_clf = SimpleDolphinClassifier()
            _starter_clf.fit_builtin_samples()
        return _starter_clf


def _get_index():
    global _index
    if _index is None:
        from datasets.synthetic import build_dataset
        X, y, _ = build_dataset(40, seed=7)
        E = np.stack([embedding_from_waveform(x, SR) for x in X])
        _index = AcousticIndex().build(
            E, [{"label": CLASSES[int(t)], "source": "simulated_benchmark"} for t in y])
    return _index


def _register(path: str) -> dict:
    info = sf.info(path)
    rec = {"id": uuid.uuid4().hex[:12], "path": path,
           "name": os.path.basename(path), "format": info.format,
           "sample_rate": int(info.samplerate), "channels": int(info.channels),
           "frames": int(info.frames), "duration_s": round(info.frames / info.samplerate, 3),
           "size_bytes": int(os.path.getsize(path))}
    _store[rec["id"]] = rec
    return rec


def _entry(audio_id: str) -> dict:
    rec = _store.get(audio_id)
    if rec is None:
        raise HTTPException(404, f"unknown audio id {audio_id!r} — upload or open-local first")
    return rec


def _read_window(rec: dict, start: float, end: float) -> np.ndarray:
    """Read ONLY [start, end) from disk (seek+read), mono at native SR."""
    sr = rec["sample_rate"]
    s0 = max(0, int(start * sr)); s1 = min(rec["frames"], int(end * sr))
    if s1 <= s0:
        return np.zeros(0, dtype=np.float32)
    with sf.SoundFile(rec["path"]) as f:
        f.seek(s0)
        data = f.read(s1 - s0, always_2d=False)
    if data.ndim > 1:
        data = data.mean(1)
    return data.astype(np.float32)


def _to_analysis(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return y
    from scipy.signal import resample as fr
    return fr(y, int(round(len(y) * SR / sr))) if len(y) else y


def _bandpass(y: np.ndarray, sr: int, lo: float | None, hi: float | None) -> np.ndarray:
    if lo is None and hi is None:
        return y
    from preprocessing.dsp import bandpass as bp
    return bp(y, sr, lo or 0.0, hi or sr / 2.0)


def _wav_bytes(y: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(y, dtype=np.float32), int(sr), format="WAV")
    return buf.getvalue()


# ------------------------------------------------------------------- health
@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASSES, "presets": PRESETS,
            "database": "simulated_benchmark (demo)"}


@app.get("/api/presets")
def presets():
    return PRESETS


# ------------------------------------------------------- upload / open-local
@app.post("/api/audio/upload")
async def upload(file: UploadFile = File(...)):
    """Stream to disk in 4 MB chunks — never await file.read() wholesale."""
    ext = os.path.splitext(file.filename or "audio.wav")[1].lower() or ".wav"
    tmp = os.path.join(UPLOAD_DIR, f"up_{uuid.uuid4().hex}{ext}")
    size = 0
    with open(tmp, "wb") as fh:
        while True:
            chunk = await file.read(CHUNK)
            if not chunk:
                break
            fh.write(chunk); size += len(chunk)
    try:
        rec = _register(tmp)
    except Exception as e:
        os.remove(tmp)
        raise HTTPException(400, f"could not parse audio header: {e}")
    rec["display_name"] = file.filename
    return rec


@app.post("/api/audio/open-local")
def open_local(body: dict):
    """Zero-copy open of a file already on this machine (multi-GB safe)."""
    path = body.get("path", "")
    if not path or not os.path.isfile(path):
        raise HTTPException(404, f"file not found: {path!r}")
    return _register(os.path.abspath(path))


@app.get("/api/audio/{audio_id}")
def audio_meta(audio_id: str):
    return _entry(audio_id)


# ------------------------------------------------------------- scan (SSE)
@app.post("/api/audio/{audio_id}/scan")
async def start_scan(audio_id: str, threshold: float = Query(0.55)):
    rec = _entry(audio_id)
    job_id = uuid.uuid4().hex[:12]
    q: queue_mod.Queue = queue_mod.Queue()  # thread-safe: worker thread -> SSE generator
    _jobs[job_id] = {"audio_id": audio_id, "status": "running", "queue": q, "result": None}

    def run():
        loop_events = []
        peaks = []  # (min, max) per overview bucket
        sr = rec["sample_rate"]; dur = rec["duration_s"]
        bucket_n = max(1, int(rec["frames"] / OVERVIEW_PEAKS))
        clf = _get_starter()
        buf = np.zeros(0, dtype=np.float32)
        pos = 0.0
        win = int(2.0 * SR); hop = int(0.5 * SR)
        t0 = time.time()
        with sf.SoundFile(rec["path"]) as f:
            for block in f.blocks(blocksize=int(BLOCK_S * sr), always_2d=False):
                if block.ndim > 1:
                    block = block.mean(1)
                # overview peaks from raw block (cheap, streaming)
                for i in range(0, len(block) - bucket_n + 1, bucket_n):
                    seg = block[i:i + bucket_n]
                    peaks.append([float(seg.min()), float(seg.max())])
                buf = np.concatenate([buf, _to_analysis(block.astype(np.float32), sr)])
                while len(buf) >= win:
                    label, conf, stats = clf._predict_window(buf[:win])
                    if conf >= threshold:
                        from models.beginner_model import PLAIN_NAMES, _explain
                        ev = {"start_s": round(pos, 2), "end_s": round(pos + 2.0, 2),
                              "label": label, "what": PLAIN_NAMES.get(label, label),
                              "confidence": round(conf, 3),
                              "confidence_pct": int(round(conf * 100)),
                              "peak_freq_hz": round(float(stats["peak_freq_hz"]), 1),
                              "explanation": _explain(label, {}, stats)}
                        if loop_events and loop_events[-1]["label"] == label and \
                                ev["start_s"] - loop_events[-1]["end_s"] <= 0.5:
                            loop_events[-1]["end_s"] = ev["end_s"]
                            loop_events[-1]["confidence_pct"] = max(
                                loop_events[-1]["confidence_pct"], ev["confidence_pct"])
                        else:
                            loop_events.append(ev)
                            q.put_nowait({"type": "event", "event": ev})
                    buf = buf[hop:]; pos += 0.5
                q.put_nowait({"type": "progress", "scanned_s": round(pos, 1),
                              "duration_s": dur, "events_found": len(loop_events)})
        q.put_nowait({"type": "done", "events": loop_events, "overview": peaks,
                      "elapsed_s": round(time.time() - t0, 2)})
        _jobs[job_id]["status"] = "done"
        _jobs[job_id]["result"] = {"events": loop_events, "overview": peaks}
        # NOTE: thread Exceptions in run() are caught below via wrapper

    def safe_run():
        try:
            run()
        except Exception as e:  # keep SSE consumers from hanging forever
            q.put_nowait({"type": "error", "message": str(e)})
            _jobs[job_id]["status"] = "error"

    threading.Thread(target=safe_run, daemon=True).start()
    return {"job_id": job_id, "audio_id": audio_id, "duration_s": rec["duration_s"]}


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job_id")
    q: queue_mod.Queue = job["queue"]

    async def gen():
        while True:
            try:
                msg = await asyncio.to_thread(q.get, True, 0.5)
            except queue_mod.Empty:
                if job["status"] != "running":
                    break
                continue
            yield f"data: {json.dumps(msg)}\n\n"
            if msg.get("type") in ("done", "error"):
                break

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------- windowed spec + clip serving
@app.get("/api/audio/{audio_id}/spectrogram")
def spectrogram(audio_id: str, start: float = 0.0, end: float = 4.0,
                fft: int = 1024, mode: str = "logmel",
                bp_low: float | None = None, bp_high: float | None = None,
                gradcam: bool = False):
    rec = _entry(audio_id)
    y = _read_window(rec, start, end)
    y = _bandpass(y, rec["sample_rate"], bp_low, bp_high)
    ya = _to_analysis(y, rec["sample_rate"])
    if mode == "logmel":
        z = log_mel(ya, SR, n_fft=fft, mode="log")
        axis = "mel"
    elif mode == "pcen":
        from feature_extraction.features import mel_power, pcen
        z = pcen(mel_power(ya, SR, n_fft=fft))
        axis = "mel"
    else:  # stft dB
        from feature_extraction.features import stft_mag
        z = (20 * np.log10(stft_mag(ya, n_fft=fft) + 1e-8)).astype(np.float32)
        axis = "stft"
    payload = {"start": start, "end": end, "sample_rate": rec["sample_rate"],
               "analysis_rate": SR, "axis": axis, "fft": fft, "mode": mode,
               "shape": list(z.shape),
               "z": np.round(z.astype(float), 3).tolist()}
    if gradcam:
        cnn = _load_cnn()
        if cnn is not None:
            try:
                from models.gradcam import gradcam_smallcnn
                cam = gradcam_smallcnn(cnn, log_mel(ya, SR, n_fft=fft))
                if cam.shape == z.shape:
                    payload["gradcam"] = np.round(cam.astype(float), 3).tolist()
            except Exception:
                pass
    return JSONResponse(payload)


_CNN = None
_CNN_TRIED = False


def _load_cnn():
    global _CNN, _CNN_TRIED
    if _CNN_TRIED:
        return _CNN
    _CNN_TRIED = True
    p = os.path.join(ROOT, "checkpoints", "small_cnn.pt")
    if not os.path.exists(p):
        return None
    try:
        import torch
        from models.cnn import SmallCNN
        m = SmallCNN(len(CLASSES))
        m.load_state_dict(torch.load(p, map_location="cpu")); m.eval()
        _CNN = m
    except Exception:
        _CNN = None
    return _CNN


@app.get("/api/audio/{audio_id}/clip")
def clip(audio_id: str, start: float = 0.0, end: float = 4.0,
         speed: float = 1.0, bp_low: float | None = None, bp_high: float | None = None):
    """Short window as WAV. speed<1 time-expands (resample) so ultrasonic
    content becomes audible in any browser."""
    rec = _entry(audio_id)
    y = _read_window(rec, start, end)
    y = _bandpass(y, rec["sample_rate"], bp_low, bp_high)
    sr = rec["sample_rate"]
    if speed != 1.0:
        from scipy.signal import resample as fr
        n = max(1, int(round(len(y) / speed)))
        y = fr(y, n)
        # keep nominal SR so duration stretches by 1/speed (pitch drops)
    return StreamingResponse(io.BytesIO(_wav_bytes(y, sr)), media_type="audio/wav",
                             headers={"Content-Disposition": f'inline; filename="clip_{start:g}_{end:g}.wav"'})


@app.api_route("/api/audio/{audio_id}/classify", methods=["GET", "POST"])
def classify_window(audio_id: str, start: float = 0.0, end: float = 2.0,
                    model: str = "starter"):
    rec = _entry(audio_id)
    y = _to_analysis(_read_window(rec, start, end), rec["sample_rate"])
    y = preprocess(y, SR)
    if model == "standard":
        cnn = _load_cnn()
        if cnn is not None:
            try:
                import torch
                lm = log_mel(y, SR)
                with torch.no_grad():
                    logits, _ = cnn(torch.tensor(lm[None]))
                    probs = torch.softmax(logits, 1).numpy()[0]
                best = int(np.argmax(probs)); conf = float(probs[best])
                return {"label": CLASSES[best], "confidence": conf,
                        "probs": {c: float(probs[i]) for i, c in enumerate(CLASSES)},
                        "model": "SmallCNN + Time-Roll", "abstained": conf < 0.55}
            except Exception:
                pass
    clf = _get_starter()
    label, conf, stats = clf._predict_window(y)
    probs = clf._clf.predict_proba([feature_vector(y, SR)])[0]
    return {"label": label, "confidence": conf, "peak_freq_hz": float(stats["peak_freq_hz"]),
            "bandwidth_hz": float(stats["bandwidth_mean"]),
            "probs": {c: float(probs[i]) for i, c in enumerate(clf.classes_)},
            "model": "Starter (Random Forest)", "abstained": conf < 0.55}


@app.get("/api/samples/{kind}")
def sample(kind: str):
    """One-click presets: generate a short simulated clip, write it to the
    upload store, register it (so scan/spectrogram/clip all work on it)."""
    from datasets.synthetic import make_clip
    mapping = {"whistle": "whistle", "click": "click", "ambient": "ambient_noise",
               "ambient_noise": "ambient_noise", "burst_pulse": "burst_pulse"}
    label = mapping.get(kind)
    if label is None:
        raise HTTPException(404, f"unknown sample {kind!r}")
    rng = np.random.default_rng(123)
    wave = make_clip(label, rng, SR, 2.0, session_style=1)
    path = os.path.join(UPLOAD_DIR, f"sample_{label}_{uuid.uuid4().hex[:8]}.wav")
    sf.write(path, wave, SR)
    rec = _register(path)
    rec["display_name"] = f"Simulated preset · {label}"
    return rec


# ------------------------------------------------------------- guided train
@app.post("/api/train/simple")
async def train_simple(body: dict | None = None):
    """Train SimpleDolphinClassifier with SSE progress. body.data_dir points
    at labelled subfolders; empty body trains on built-in samples."""
    job_id = uuid.uuid4().hex[:12]
    q: queue_mod.Queue = queue_mod.Queue()
    _jobs[job_id] = {"status": "running", "queue": q, "result": None}
    data_dir = (body or {}).get("data_dir") or ""

    def run():
        try:
            clf = SimpleDolphinClassifier()
            q.put_nowait({"type": "progress", "step": "loading", "pct": 10})
            if data_dir:
                res = clf.fit(data_dir) if os.path.isdir(data_dir) else clf.fit_builtin_samples()
            else:
                res = clf.fit_builtin_samples()
            global _starter_clf
            with _lock:
                _starter_clf = clf
            q.put_nowait({"type": "progress", "step": "training", "pct": 80})
            q.put_nowait({"type": "done", "result": {
                "classes": [str(c) for c in clf.classes_],
                "accuracy": clf.train_accuracy_, "n_train": res["n_train"]}})
            _jobs[job_id]["status"] = "done"
        except Exception as e:
            q.put_nowait({"type": "error", "message": str(e)})
            _jobs[job_id]["status"] = "error"

    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job_id}


# ------------------------------------------------------------------- legacy
@app.post("/search")
async def search(file: UploadFile, top_k: int = 10):
    data, sr = sf.read(io.BytesIO(await file.read()))
    if data.ndim > 1:
        data = data.mean(1)
    wave = _to_analysis(data.astype(np.float32), sr)
    wave = preprocess(wave, SR)
    return {"results": _get_index().search(embedding_from_waveform(wave, SR), top_k=top_k)}


@app.get("/api/audio/{audio_id}/raven")
def raven_export(audio_id: str, job_id: str | None = None,
                 bp_low: float | None = None, bp_high: float | None = None):
    """Raven Pro selection table for a finished scan (tab-delimited)."""
    _entry(audio_id)  # 404 if unknown
    events = None
    if job_id and job_id in _jobs and _jobs[job_id].get("result"):
        events = _jobs[job_id]["result"].get("events")
    if events is None:
        raise HTTPException(404, "no finished scan for this audio — POST /scan first (pass ?job_id=…)")
    from preprocessing.dsp import raven_selection_table
    rows = [{"begin_s": e["start_s"], "end_s": e["end_s"],
             "label_name": e.get("what") or e.get("label", ""),
             "peak_conf": e.get("confidence", e.get("confidence_pct", 0) / 100.0)} for e in events]
    rec = _store[audio_id]
    lo = bp_low if bp_low is not None else 0.0
    hi = bp_high if bp_high is not None else rec["sample_rate"] / 2.0
    txt = raven_selection_table(rows, [], (lo, hi))
    return PlainTextResponse(txt, media_type="text/plain; charset=utf-8",
                             headers={"Content-Disposition": 'attachment; filename="raven_selection_table.txt"'})


@app.get("/api/benchmarks")
def benchmarks():
    """Real OpenWhistle + synthetic metrics, straight from reports/ (unchanged)."""
    out = {}
    for slug in ("real_benchmark", "foundation_benchmark", "real_cnn_ablation",
                 "leakage_diagnostic_simulated", "sklearn_baseline_report", "small_cnn_test_report"):
        p = os.path.join(ROOT, "reports", f"{slug}.json")
        if os.path.exists(p):
            out[slug] = json.load(open(p))
    return out


# ------------------------------------------------------------- static mount
_DIST = os.path.join(ROOT, "web", "dist")
if os.path.isdir(_DIST):
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="web")
else:
    @app.get("/")
    def root_hint():
        return {"service": "DELPHINUS API", "ui": "React bundle not built — run: cd web && npm install && npm run build",
                "docs": "/docs"}
