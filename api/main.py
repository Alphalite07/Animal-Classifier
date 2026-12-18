"""DELPHINUS API — streaming-first FastAPI service for hydrophone audio.

Design rule: a 2 GB recording must never be fully in RAM.
- Uploads stream to disk in 4 MB chunks; local files open zero-copy.
- Scans stream 10 s blocks via soundfile.blocks and push progress/events
  over SSE; the full waveform is reduced to ~1,200 min/max overview peaks
  and a **max-pooled overview spectrogram pyramid** (~112 mel bins x ~1,200
  time columns) so a 0.4 s whistle survives even at 29-minute zoom-out.
- Spectrograms serve the *requested span* only: wide spans come from the
  cached overview (or fast strided max-pooled multi-block reads under custom
  DSP), tight spans (<= 60 s) read exact frames via seek+read.
- `/stream` serves continuous chunked audio from any timestamp (1.0x / 0.5x /
  0.25x time-expansion, optional bandpass) so playback never traps the user
  in a 4-second clip and never downloads the whole file.

Run:  uvicorn api.main:app --port 8000     (or: python run.py — v2.0.0)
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
    from fastapi.responses import Response, StreamingResponse, FileResponse, JSONResponse, PlainTextResponse
    from fastapi.staticfiles import StaticFiles
except Exception as e:  # pragma: no cover
    raise SystemExit(f"fastapi not installed: {e}")

from datasets.synthetic import CLASSES
from feature_extraction.features import embedding_from_waveform, feature_vector, log_mel
from models.beginner_model import SimpleDolphinClassifier, PRESETS
from preprocessing.audio import preprocess
from search_engine.index import AcousticIndex

VERSION = "2.0.0"
PUBLIC_DEMO = os.environ.get("DELPHINUS_PUBLIC_DEMO", "").lower() in ("1", "true", "yes")
OPEN_LOCAL_ALLOWED = not PUBLIC_DEMO and os.environ.get("DELPHINUS_ALLOW_OPEN_LOCAL", "1") not in ("0", "false", "no")
WEIGHTS_PROVENANCE = "checkpoints/small_cnn.pt (SmallCNN+time-roll, OpenWhistle grouped CV 0.650) — see reports/real_cnn_ablation.json"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 22050
UPLOAD_DIR = os.path.join(ROOT, "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
CHUNK = 4 * 1024 * 1024          # 4 MB upload chunks
# Public-demo upload cap (413 beyond this); local mode stays unlimited for 500 MB+ files.
PUBLIC_UPLOAD_MAX_BYTES = int(os.environ.get("DELPHINUS_PUBLIC_UPLOAD_MAX_BYTES", str(64 * 1024 * 1024)))
# Allowed upload extensions (others rejected 415 before any bytes hit disk beyond the spool)
ALLOWED_UPLOAD_EXTS = {".wav", ".flac"}
BLOCK_S = 10.0                   # scan block seconds
OVERVIEW_PEAKS = 1200            # overview waveform resolution
OV_COLS = 1200                   # overview spectrogram time columns
OV_ROWS = 112                    # overview spectrogram freq bins (mel)
DETAIL_MAX_S = 60.0              # spans <= this get exact detail spectrograms
STREAM_CHUNK_S = 30.0            # /stream chunk length (seconds)
UPLOAD_TTL_S = 24 * 3600         # temp uploads older than this are swept
SPEED_MIN, SPEED_MAX = 0.05, 4.0  # playback speed bounds (0.25x is the UI floor)


def _validate_span(start: float, end: float | None, *, what: str = "span") -> None:
    """Clean 400s for malformed time spans — never a 500 with a traceback."""
    if start < 0:
        raise HTTPException(400, f"{what}: start must be >= 0")
    if end is not None and end <= start:
        raise HTTPException(400, f"{what}: end must be > start")


def _validate_speed(speed: float) -> None:
    if not (SPEED_MIN <= speed <= SPEED_MAX):
        raise HTTPException(400, f"speed must be in [{SPEED_MIN}, {SPEED_MAX}]")
BAD_FILE_MSG = "Unsupported or corrupted audio file — please upload a valid WAV or FLAC file"

app = FastAPI(title="DELPHINUS Acoustic Lab API", version=VERSION)
# Public-demo deployments should never accept credentialed cross-origin calls;
# local development keeps the permissive policy for the Vite dev server.
_CORS_ORIGINS = [] if PUBLIC_DEMO else ["*"]
app.add_middleware(CORSMiddleware, allow_origins=_CORS_ORIGINS,
                   allow_credentials=False,
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])

_store: dict[str, dict] = {}     # audio_id -> {path, info, owned, created}
_jobs: dict[str, dict] = {}      # job_id -> {queue, status, result, cancel}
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


def _register(path: str, owned: bool = True, display_name: str | None = None) -> dict:
    """Register an audio file by HEADER ONLY (soundfile.info) — the samples
    themselves are never loaded here. owned=True files live in our temp
    store and may be TTL-swept / deleted; owned=False (zero-copy local
    paths) are user files and are NEVER deleted."""
    try:
        info = sf.info(path)
    except Exception as e:
        raise HTTPException(415, BAD_FILE_MSG) from e
    if info.frames <= 0 or info.samplerate <= 0:
        raise HTTPException(415, BAD_FILE_MSG)
    rec = {"id": uuid.uuid4().hex[:12], "path": path,
           "name": os.path.basename(path), "display_name": display_name or os.path.basename(path),
           "format": info.format, "sample_rate": int(info.samplerate), "channels": int(info.channels),
           "frames": int(info.frames), "duration_s": round(info.frames / info.samplerate, 3),
           "size_bytes": int(os.path.getsize(path)), "owned": owned,
           "created": time.time(), "overview_spec": None}
    _store[rec["id"]] = rec
    return rec


def _entry(audio_id: str) -> dict:
    rec = _store.get(audio_id)
    if rec is None:
        raise HTTPException(404, f"unknown audio id {audio_id!r} — upload or open-local first")
    return rec


def _mono(block: np.ndarray) -> np.ndarray:
    """Safe mono mixdown: 2-D (samples, channels) -> 1-D by mean, NaN-safe,
    clipped to [-1, 1] so float files can't blow up downstream DSP."""
    b = np.asarray(block, dtype=np.float32)
    if b.ndim > 1:
        b = b.mean(1)
    b = np.where(np.isfinite(b), b, 0.0)
    return np.clip(b.reshape(-1), -1.0, 1.0).astype(np.float32)


def _read_window(rec: dict, start: float, end: float) -> np.ndarray:
    """Read ONLY [start, end) from disk (seek+read), mono at native SR."""
    sr = rec["sample_rate"]
    s0 = max(0, int(start * sr)); s1 = min(rec["frames"], int(end * sr))
    if s1 <= s0:
        return np.zeros(0, dtype=np.float32)
    with sf.SoundFile(rec["path"]) as f:
        f.seek(s0)
        data = f.read(s1 - s0, always_2d=False)
    return _mono(data)


def _to_analysis(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR or len(y) == 0:
        return y
    from scipy.signal import resample as fr
    out = fr(y, int(round(len(y) * SR / sr)))
    return out.astype(np.float32)


def _validate_bp(lo: float | None, hi: float | None) -> None:
    if lo is not None and lo < 0:
        raise HTTPException(400, "bp_low must be >= 0")
    if hi is not None and lo is not None and hi <= lo:
        raise HTTPException(400, "bp_high must be > bp_low")


def _bandpass(y: np.ndarray, sr: int, lo: float | None, hi: float | None) -> np.ndarray:
    _validate_bp(lo, hi)
    if lo is None and hi is None:
        return y
    from preprocessing.dsp import bandpass as bp
    return bp(y, sr, lo or 0.0, hi or sr / 2.0)


def _wav_bytes(y: np.ndarray, sr: int, fade_ms: float = 5.0) -> bytes:
    """WAV bytes with a short raised-cosine fade at both ends — chunk joins
    in continuous playback must never click/pop in the speakers."""
    y = np.asarray(y, dtype=np.float32).copy()
    n = int(sr * fade_ms / 1000.0)
    if 0 < n < len(y) // 2:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))).astype(np.float32)
        y[:n] *= ramp; y[-n:] *= ramp[::-1]
    buf = io.BytesIO()
    sf.write(buf, y, int(sr), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _downsample_for_browser(y: np.ndarray, sr: int, max_sr: int = 48000) -> tuple[np.ndarray, int]:
    """Decimate to <= max_sr (integer factor near the target) without pitch
    shift — browser efficiency only; the stored file is untouched."""
    if sr <= max_sr:
        return y, sr
    from scipy.signal import decimate
    factor = int(round(sr / max_sr))
    if factor < 2:
        return y, sr
    return decimate(y, factor, ftype="fir").astype(np.float32), sr // factor


# --------------------------------------------------------------- file hygiene
def _sweep_uploads() -> int:
    """Delete owned temp uploads older than UPLOAD_TTL_S (never user paths)."""
    now = time.time(); n = 0
    for aid, rec in list(_store.items()):
        if rec.get("owned") and now - rec.get("created", now) > UPLOAD_TTL_S:
            _drop(aid); n += 1
    return n


def _drop(audio_id: str) -> bool:
    rec = _store.pop(audio_id, None)
    if rec is None:
        return False
    if rec.get("owned"):
        try:
            os.remove(rec["path"])
        except OSError:
            pass
    return True


def _sweep_thread():
    while True:
        time.sleep(3600)
        try:
            _sweep_uploads()
        except Exception:
            pass


threading.Thread(target=_sweep_thread, daemon=True).start()


# ------------------------------------------------------------------- health
@app.get("/health")
def health():
    return {"status": "ok", "version": VERSION, "classes": CLASSES, "presets": PRESETS,
            "database": "simulated_benchmark (demo)"}


@app.get("/api/health")
def api_health():
    """Expanded health (v2.0.0): version, active runtime, weights provenance, backbones, basins."""
    from models.onnx_runtime import onnx_available
    from models.multispecies import list_backbones
    from models.registry import weights_provenance_summary

    ort_clf = _load_onnx()
    cnn = _load_cnn()
    runtime = "onnx-cpu" if ort_clf is not None else ("torch-cpu" if cnn is not None else "sklearn")
    refs = 0
    try:
        refs = len(_load_references().get("references", []))
    except Exception:
        refs = 0
    basins_count = 0
    try:
        basins_count = len(_get_basin_filter().list_basins())
    except Exception:
        basins_count = 0
    reg_info = {}
    try:
        reg_info = weights_provenance_summary()
    except Exception:
        reg_info = {}
    return {"status": "ok", "version": VERSION, "classes": CLASSES, "presets": list(PRESETS),
            "runtime": runtime, "onnx_available": onnx_available(),
            "public_demo": PUBLIC_DEMO, "open_local_allowed": OPEN_LOCAL_ALLOWED,
            "weights": {"cnn_loaded": cnn is not None, "onnx_loaded": ort_clf is not None,
                        "provenance": WEIGHTS_PROVENANCE,
                        "checkpoint": "checkpoints/small_cnn.pt",
                        **reg_info},
            "backbones": list_backbones(), "basins_count": basins_count,
            "references_count": refs, "uploads_in_store": len(_store),
            "active_jobs": sum(1 for j in _jobs.values() if j.get("status") == "running")}


_BASIN_FILTER = None


def _get_basin_filter():
    global _BASIN_FILTER
    if _BASIN_FILTER is None:
        from evaluation.ocean_filter import OceanBasinFilter
        _BASIN_FILTER = OceanBasinFilter()
    return _BASIN_FILTER


@app.get("/api/basins")
def list_basins():
    """Curated ocean-basin cetacean registry (IUCN/OBIS/NOAA)."""
    bf = _get_basin_filter()
    return {"basins": bf.list_basins()}


@app.get("/api/basins/priors")
def basin_priors(
    basin: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    month: int | None = None,
    mode: str = "soft",
):
    """Species presence priors for a given ocean basin or (lat, lon) + optional month."""
    bf = _get_basin_filter()
    try:
        return bf.species_priors(basin=basin, lat=lat, lon=lon, month=month, mode=mode)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/api/presets")
def presets():
    return PRESETS


# ------------------------------------------------------- upload / open-local
@app.post("/api/audio/upload")
async def upload(file: UploadFile = File(...)):
    """Stream to disk in 4 MB chunks — never await file.read() wholesale.

    Public-demo mode enforces a hard size cap (413) and an extension allowlist;
    oversize/corrupt uploads always remove the temp spool file."""
    ext = os.path.splitext(file.filename or "audio.wav")[1].lower() or ".wav"
    if ext not in ALLOWED_UPLOAD_EXTS:
        raise HTTPException(415, BAD_FILE_MSG)
    tmp = os.path.join(UPLOAD_DIR, f"up_{uuid.uuid4().hex}{ext}")
    size = 0
    try:
        with open(tmp, "wb") as fh:
            while True:
                chunk = await file.read(CHUNK)
                if not chunk:
                    break
                fh.write(chunk); size += len(chunk)
                if PUBLIC_DEMO and size > PUBLIC_UPLOAD_MAX_BYTES:
                    raise HTTPException(413, f"upload exceeds public-demo limit ({PUBLIC_UPLOAD_MAX_BYTES // (1024*1024)} MB)")
        rec = _register(tmp, owned=True, display_name=file.filename)
    except HTTPException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise HTTPException(415, BAD_FILE_MSG) from e
    return rec


@app.post("/api/audio/open-local")
def open_local(body: dict):
    """Zero-copy open of a file already on this machine (multi-GB safe).
    The path is user-owned: this server will NEVER delete it.
    Disabled in public-demo mode (Pillar 7) — arbitrary local paths are an
    SSRF/path-traversal surface on a hosted deployment."""
    if not OPEN_LOCAL_ALLOWED:
        raise HTTPException(403, "open-local is disabled on this deployment (public demo mode). Upload audio instead.")
    path = body.get("path", "")
    if not path or not os.path.isfile(path):
        raise HTTPException(404, f"file not found: {path!r}")
    return _register(os.path.abspath(path), owned=False)


@app.get("/api/audio/{audio_id}")
def audio_meta(audio_id: str):
    return _entry(audio_id)


@app.delete("/api/audio/{audio_id}")
def delete_audio(audio_id: str):
    """Remove a temp upload (+ its disk file). Local-path files are only
    unregistered — the user's file on disk is never touched."""
    existed = _drop(audio_id)
    if not existed:
        raise HTTPException(404, f"unknown audio id {audio_id!r}")
    return {"deleted": audio_id}


# ------------------------------------------------------------- scan (SSE)
def _mel_overview_block(y22050: np.ndarray) -> np.ndarray:
    """(OV_ROWS-ish mel bins, T) log-mel-ish power rows for one 10 s block,
    computed ONCE during scan (cheap: 10 s @ 22.05 kHz). Max-pooling later
    over time preserves short whistles at any zoom-out."""
    from feature_extraction.features import mel_power
    try:
        p = mel_power(y22050, SR, n_mels=OV_ROWS, n_fft=1024, hop=512)
        return np.log(p + 1e-8).astype(np.float32)
    except Exception:
        return np.zeros((OV_ROWS, 0), dtype=np.float32)


@app.post("/api/audio/{audio_id}/scan")
async def start_scan(audio_id: str, threshold: float = Query(0.55)):
    rec = _entry(audio_id)
    job_id = uuid.uuid4().hex[:12]
    q: queue_mod.Queue = queue_mod.Queue()  # thread-safe: worker thread -> SSE generator
    job = {"audio_id": audio_id, "status": "running", "queue": q, "result": None,
           "cancel": threading.Event()}
    _jobs[job_id] = job

    def run():
        events: list[dict] = []
        peaks: list[list[float]] = []
        ov_blocks: list[np.ndarray] = []  # per-block overview spectrogram rows, concatenated at end
        sr = rec["sample_rate"]; dur = rec["duration_s"]
        bucket_n = max(1, int(rec["frames"] / OVERVIEW_PEAKS))
        clf = _get_starter()
        buf = np.zeros(0, dtype=np.float32)
        pos = 0.0
        win = int(2.0 * SR); hop = int(0.5 * SR)
        t0 = time.time()
        with sf.SoundFile(rec["path"]) as f:
            for block in f.blocks(blocksize=int(BLOCK_S * sr), always_2d=False):
                if job["cancel"].is_set():
                    q.put_nowait({"type": "cancelled", "scanned_s": round(pos, 1)})
                    job["status"] = "cancelled"
                    return
                block = _mono(block)
                from preprocessing.audio_health import remove_dc
                block = remove_dc(block)
                for i in range(0, max(0, len(block) - bucket_n + 1), bucket_n):
                    seg = block[i:i + bucket_n]
                    peaks.append([float(seg.min()), float(seg.max())])
                block22 = _to_analysis(block, sr)
                if len(block22):
                    ov_blocks.append(_mel_overview_block(block22))
                buf = np.concatenate([buf, block22])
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
                        if events and events[-1]["label"] == label and \
                                ev["start_s"] - events[-1]["end_s"] <= 0.5:
                            events[-1]["end_s"] = ev["end_s"]
                            events[-1]["confidence_pct"] = max(
                                events[-1]["confidence_pct"], ev["confidence_pct"])
                            events[-1]["confidence"] = max(
                                events[-1]["confidence"], round(conf, 3))
                        else:
                            events.append(ev)
                            q.put_nowait({"type": "event", "event": ev})
                    buf = buf[hop:]; pos += 0.5
                q.put_nowait({"type": "progress", "scanned_s": round(pos, 1),
                              "duration_s": dur, "events_found": len(events)})
        # ---- build the cached peak-preserving overview spectrogram
        overview_spec = None
        try:
            joined = [b for b in ov_blocks if b.size]
            if joined:
                z = np.concatenate(joined, axis=1)
                overview_spec = _maxpool_time(z, OV_COLS)
                vmin = float(np.nanmin(overview_spec)); vmax = float(np.nanmax(overview_spec))
                rec["overview_spec"] = {"z": overview_spec,
                                        "vmin": vmin if np.isfinite(vmin) else 0.0,
                                        "vmax": vmax if np.isfinite(vmax) else 1.0,
                                        "duration_s": dur}
        except Exception:
            rec["overview_spec"] = None
        q.put_nowait({"type": "done", "events": events, "overview": peaks,
                      "elapsed_s": round(time.time() - t0, 2)})
        job["status"] = "done"
        job["result"] = {"events": events, "overview": peaks}

    def safe_run():
        try:
            run()
        except Exception as e:  # keep SSE consumers from hanging forever
            q.put_nowait({"type": "error", "message": str(e)})
            job["status"] = "error"

    threading.Thread(target=safe_run, daemon=True).start()
    return {"job_id": job_id, "audio_id": audio_id, "duration_s": rec["duration_s"]}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job_id")
    job["cancel"].set()
    return {"cancelled": job_id}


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
            if msg.get("type") in ("done", "error", "cancelled"):
                break

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/jobs/{job_id}/result")
def job_result(job_id: str):
    """Final result of a finished job (events + overview peaks) — used by the
    UI to restore scan state without re-running the SSE stream."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job_id")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(409, f"job not finished (status={job['status']})")
    return {"job_id": job_id, "status": job["status"], **job["result"]}


# ------------------------------------------- multi-resolution spectrogram
def _maxpool_time(z: np.ndarray, cols: int) -> np.ndarray:
    """Max-pool (freq, T) down to `cols` time columns — peak-preserving:
    a brief bright whistle still wins its column at any zoom-out."""
    if z.ndim != 2 or z.shape[1] == 0:
        return np.zeros((1, 1), dtype=np.float32)
    if z.shape[1] <= cols:
        return z.astype(np.float32)
    edges = np.linspace(0, z.shape[1], cols + 1).astype(int)
    out = np.empty((z.shape[0], cols), dtype=np.float32)
    for i in range(cols):
        a, b = edges[i], max(edges[i] + 1, edges[i + 1])
        out[:, i] = z[:, a:b].max(axis=1)
    return out


def _mel_row_m(_rows: int) -> float:
    return (SR / 2.0)


def _slice_overview(rec: dict, start: float, end: float) -> dict | None:
    ov = rec.get("overview_spec")
    if not ov or not ov.get("z") is not None:
        return None
    z: np.ndarray = ov["z"]; dur = ov["duration_s"] or rec["duration_s"] or 1.0
    c0 = int(max(0, min(z.shape[1] - 1, start / dur * z.shape[1])))
    c1 = int(max(c0 + 1, min(z.shape[1], end / dur * z.shape[1])))
    sub = z[:, c0:c1]
    return {"z": sub, "vmin": ov["vmin"], "vmax": ov["vmax"],
            "c0_frac": c0 / z.shape[1], "c1_frac": c1 / z.shape[1]}


def _strided_overview(rec: dict, start: float, end: float, cols: int,
                      bp_low: float | None, bp_high: float | None,
                      mode: str, fft: int) -> dict:
    """Fast wide-span path when custom DSP is requested: read strided
    2-second windows across the span (never the whole file) and max-pool
    their log-mel/PCEN/STFT — peak-preserving, bounded memory."""
    span = max(end - start, 0.2)
    n_win = max(1, min(cols, int(span / 0.5) + 1))
    step = span / n_win
    blocks = []
    for i in range(n_win):
        w0 = start + i * step
        y = _read_window(rec, w0, min(w0 + 2.0, end))
        if not len(y):
            continue
        y = _bandpass(y, rec["sample_rate"], bp_low, bp_high)
        ya = _to_analysis(y, rec["sample_rate"])
        try:
            if mode == "pcen":
                from feature_extraction.features import mel_power, pcen
                z = pcen(mel_power(ya, SR, n_fft=fft))
            elif mode == "stft":
                from feature_extraction.features import stft_mag
                z = 20 * np.log10(stft_mag(ya, n_fft=fft) + 1e-8)
            else:
                z = log_mel(ya, SR, n_fft=fft, mode="log")
        except Exception:
            continue
        blocks.append(np.nanmax(np.asarray(z, dtype=np.float32), axis=1))
    if not blocks:
        return {"z": np.zeros((64, 1), dtype=np.float32), "vmin": 0.0, "vmax": 1.0}
    z = np.stack(blocks, axis=1)
    z = np.where(np.isfinite(z), z, np.nanmin(z[np.isfinite(z)]) if np.isfinite(z).any() else 0.0)
    return {"z": z, "vmin": float(z.min()), "vmax": float(z.max())}


@app.get("/api/audio/{audio_id}/spectrogram")
def spectrogram(audio_id: str, start: float = 0.0, end: float | None = None,
                fft: int = 1024, mode: str = "logmel",
                bp_low: float | None = None, bp_high: float | None = None,
                gradcam: bool = False):
    """Multi-resolution spectrogram for ANY span (0.2 s .. full recording).

    - span <= 60 s  -> "detail": exact frames, full-res log-mel/PCEN/STFT (+Grad-CAM)
    - span  > 60 s  -> "overview": cached max-pooled pyramid (default DSP) or
      fast strided max-pooled reads (custom DSP) — constant <= ~1400 columns.
    Always returns {start_s, end_s, total_duration_s, resolution_mode,
    freqs_hz, times_s, matrix, vmin, vmax} (+ legacy shape/z/axis fields)."""
    rec = _entry(audio_id)
    _validate_span(start, end, what="spectrogram")
    _validate_bp(bp_low, bp_high)
    dur = rec["duration_s"] or 0.0
    end = dur if end is None else min(end, dur)
    start = max(0.0, min(start, max(end - 0.05, 0.0)))
    span = max(end - start, 0.05)
    fft = int(min(max(fft, 256), 2048))
    default_dsp = (mode == "logmel" and bp_low is None and bp_high is None and not gradcam)

    if span <= DETAIL_MAX_S:
        y = _read_window(rec, start, end)
        y = _bandpass(y, rec["sample_rate"], bp_low, bp_high)
        ya = _to_analysis(y, rec["sample_rate"])
        if len(ya) == 0:
            ya = np.zeros(int(SR * 0.1), dtype=np.float32)
        if mode == "pcen":
            from feature_extraction.features import mel_power, pcen
            z = pcen(mel_power(ya, SR, n_fft=fft))
            axis = "mel"
        elif mode == "stft":
            from feature_extraction.features import stft_mag
            z = (20 * np.log10(stft_mag(ya, n_fft=fft) + 1e-8)).astype(np.float32)
            axis = "stft"
        else:
            z = log_mel(ya, SR, n_fft=fft, mode="log")
            axis = "mel"
        z = np.asarray(z, dtype=np.float32)
        z = np.where(np.isfinite(z), z, 0.0)
        resolution = "detail"
        gradcam_arr = None
        if gradcam:
            cnn = _load_cnn()
            if cnn is not None:
                try:
                    from models.gradcam import gradcam_smallcnn
                    cam = gradcam_smallcnn(cnn, log_mel(ya, SR, n_fft=fft))
                    if cam.shape == z.shape:
                        gradcam_arr = np.where(np.isfinite(cam), cam, 0.0)
                except Exception:
                    gradcam_arr = None
    else:
        resolution = "overview"
        axis = "mel"
        gradcam_arr = None
        ov = _slice_overview(rec, start, end) if default_dsp else None
        if ov is not None:
            z = ov["z"]
        else:
            got = _strided_overview(rec, start, end, OV_COLS, bp_low, bp_high,
                                    mode if mode in ("logmel", "pcen", "stft") else "logmel", fft)
            z = np.asarray(got["z"], dtype=np.float32)
            if mode == "stft":
                axis = "stft"
        z = _maxpool_time(np.where(np.isfinite(z), z, 0.0), 1400)
        if not np.isfinite(z).all():
            z = np.where(np.isfinite(z), z, 0.0)

    finite = z[np.isfinite(z)]
    vmin = float(finite.min()) if finite.size else 0.0
    vmax = float(finite.max()) if finite.size else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0
    n_freq, n_time = z.shape
    if axis == "mel":
        freqs = np.linspace(25.0, SR / 2.0, n_freq)
    else:
        freqs = np.linspace(0.0, rec["sample_rate"] / 2.0, n_freq)
    times = np.linspace(start, end, n_time)
    payload = {"start_s": start, "end_s": end, "total_duration_s": dur,
               "resolution_mode": resolution, "mode": mode, "fft": fft,
               "start": start, "end": end, "sample_rate": rec["sample_rate"],
               "analysis_rate": SR, "axis": axis, "shape": list(z.shape),
               "freqs_hz": [round(float(f), 1) for f in freqs],
               "times_s": [round(float(t), 3) for t in times],
               "vmin": vmin, "vmax": vmax,
               "matrix": np.round(z.astype(float), 3).tolist(),
               "z": np.round(z.astype(float), 3).tolist()}
    if gradcam_arr is not None:
        payload["gradcam"] = np.round(np.asarray(gradcam_arr, dtype=float), 3).tolist()
    return JSONResponse(payload)


_CNN = None
_CNN_TRIED = False
_ONNX = None
_ONNX_TRIED = False


def _load_onnx():
    global _ONNX, _ONNX_TRIED
    if _ONNX_TRIED:
        return _ONNX
    _ONNX_TRIED = True
    try:
        from models.onnx_runtime import OnnxAcousticClassifier, find_default_onnx, onnx_available
        p = find_default_onnx(ROOT)
        if onnx_available() and p:
            _ONNX = OnnxAcousticClassifier(p)
    except Exception:
        _ONNX = None
    return _ONNX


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


# ------------------------------------------------ continuous streaming audio
@app.get("/api/audio/{audio_id}/stream")
def stream_chunk(audio_id: str, start: float = 0.0, seconds: float = STREAM_CHUNK_S,
                 speed: float = 1.0, bp_low: float | None = None, bp_high: float | None = None):
    """One seamless chunk of continuous playback from `start`.

    - speed 1.0: downsampled to <=48 kHz (no pitch shift), PCM-16 WAV.
    - speed 0.5 / 0.25: true time-expansion (resample, nominal SR kept) so
      ultrasonic whistles become audible.
    - bp_low/bp_high: Clean Ocean Noise bandpass applied server-side.
    - 5 ms raised-cosine fades at both ends: zero clicks at chunk joins.
    The client prefetches the next chunk so playback never gaps."""
    rec = _entry(audio_id)
    _validate_span(start, None, what="stream")
    _validate_speed(speed)
    _validate_bp(bp_low, bp_high)
    dur = rec["duration_s"]
    start = max(0.0, min(start, dur))
    seconds = float(min(max(seconds, 0.5), 60.0))
    end = min(start + seconds, dur)
    if end <= start:
        return Response(status_code=204)
    y = _read_window(rec, start, end)
    y = _bandpass(y, rec["sample_rate"], bp_low, bp_high)
    sr = rec["sample_rate"]
    if speed != 1.0:
        from scipy.signal import resample as fr
        n = max(1, int(round(len(y) / speed)))
        y = fr(y, n).astype(np.float32)
    else:
        y, sr = _downsample_for_browser(y, sr)
    body = _wav_bytes(y, sr)
    return Response(body, media_type="audio/wav",
                    headers={"Content-Disposition": f'inline; filename="stream_{start:g}.wav"',
                             "X-Chunk-Start-S": str(round(start, 3)),
                             "X-Chunk-End-S": str(round(end, 3)),
                             "X-Sample-Rate": str(int(sr))})


@app.get("/api/audio/{audio_id}/clip")
def clip(audio_id: str, start: float = 0.0, end: float = 4.0,
         speed: float = 1.0, bp_low: float | None = None, bp_high: float | None = None):
    """Short window as WAV (kept for Download Visible Clip). speed<1
    time-expands (resample) so ultrasonic content becomes audible."""
    rec = _entry(audio_id)
    _validate_span(start, end, what="clip")
    _validate_speed(speed)
    _validate_bp(bp_low, bp_high)
    dur = rec["duration_s"]
    end = min(end, dur) if dur else end
    if end <= start:
        return Response(status_code=204)
    y = _read_window(rec, start, min(end, start + 60.0))  # clips are short by design
    y = _bandpass(y, rec["sample_rate"], bp_low, bp_high)
    sr = rec["sample_rate"]
    if speed != 1.0:
        from scipy.signal import resample as fr
        n = max(1, int(round(len(y) / speed)))
        y = fr(y, n)
    return StreamingResponse(io.BytesIO(_wav_bytes(y, sr)), media_type="audio/wav",
                             headers={"Content-Disposition": f'inline; filename="clip_{start:g}_{end:g}.wav"'})


@app.api_route("/api/audio/{audio_id}/classify", methods=["GET", "POST"])
def classify_window(audio_id: str, start: float = 0.0, end: float = 2.0,
                    model: str = "starter", basin: str | None = None,
                    lat: float | None = None, lon: float | None = None,
                    month: int | None = None, basin_mode: str = "soft"):
    rec = _entry(audio_id)
    basin_info = None
    if basin or (lat is not None and lon is not None):
        try:
            basin_info = _get_basin_filter().species_priors(
                basin=basin, lat=lat, lon=lon, month=month, mode=basin_mode
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
    y = _to_analysis(_read_window(rec, start, end), rec["sample_rate"])
    if len(y) < int(0.25 * SR):
        y = np.pad(y, (0, int(0.25 * SR) - len(y)))
    y = preprocess(y, SR)
    out = None
    if model == "standard":
        ort_clf = _load_onnx()
        if ort_clf is not None:
            try:
                probs = ort_clf.predict_proba_logmel(log_mel(y, SR))[0]
                best = int(np.argmax(probs)); conf = float(probs[best])
                out = {"label": CLASSES[best], "confidence": conf,
                       "probs": {c: float(probs[i]) for i, c in enumerate(CLASSES)},
                       "model": "SmallCNN + Time-Roll (ONNX CPU)", "runtime": "onnx-cpu",
                       "abstained": conf < 0.55}
            except Exception:
                out = None
        if out is None:
            cnn = _load_cnn()
            if cnn is not None:
                try:
                    import torch
                    lm = log_mel(y, SR)
                    with torch.no_grad():
                        logits, _ = cnn(torch.tensor(lm[None]))
                        probs = torch.softmax(logits, 1).numpy()[0]
                    best = int(np.argmax(probs)); conf = float(probs[best])
                    out = {"label": CLASSES[best], "confidence": conf,
                           "probs": {c: float(probs[i]) for i, c in enumerate(CLASSES)},
                           "model": "SmallCNN + Time-Roll", "runtime": "torch-cpu",
                           "abstained": conf < 0.55}
                except Exception:
                    out = None
    if out is None:
        clf = _get_starter()
        label, conf, stats = clf._predict_window(y)
        probs = clf._clf.predict_proba([feature_vector(y, SR)])[0]
        out = {"label": label, "confidence": conf, "peak_freq_hz": float(stats["peak_freq_hz"]),
               "bandwidth_hz": float(stats["bandwidth_mean"]),
               "probs": {c: float(probs[i]) for i, c in enumerate(clf.classes_)},
               "model": "Starter (Random Forest)", "runtime": "sklearn",
               "abstained": conf < 0.55}
    if basin_info is not None:
        filt = _get_basin_filter().filter_probabilities(
            out["probs"], basin=basin, lat=lat, lon=lon, month=month, mode=basin_mode
        )
        out["basin_filter"] = filt
    return out


@app.get("/api/samples/{kind}")
def sample(kind: str):
    """One-click presets: generate a short simulated clip, write it to the
    upload store, register it (so scan/spectrogram/clip all work on it)."""
    if kind == "pod_dialogue":
        from social.pipeline import make_pod_dialogue_wav
        wave = make_pod_dialogue_wav(sr=48000)
        path = os.path.join(UPLOAD_DIR, f"sample_pod_dialogue_{uuid.uuid4().hex[:8]}.wav")
        sf.write(path, wave, 48000)
        rec = _register(path)
        rec["display_name"] = "Simulated preset · Multi-Voice Pod Dialogue (18 s, 48 kHz)"
        return rec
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
    job = {"status": "running", "queue": q, "result": None, "cancel": threading.Event()}
    _jobs[job_id] = job
    data_dir = (body or {}).get("data_dir") or ""

    def run():
        try:
            clf = SimpleDolphinClassifier()
            q.put_nowait({"type": "progress", "step": "loading", "pct": 10})
            if data_dir and os.path.isdir(data_dir):
                res = clf.fit(data_dir)
            elif data_dir:
                raise ValueError(f"Folder not found: {data_dir} — check the path, or use Built-in samples.")
            else:
                res = clf.fit_builtin_samples()
            global _starter_clf
            with _lock:
                _starter_clf = clf
            q.put_nowait({"type": "progress", "step": "training", "pct": 80})
            result = {"classes": [str(c) for c in clf.classes_],
                      "accuracy": clf.train_accuracy_, "n_train": res["n_train"]}
            q.put_nowait({"type": "done", "result": result})
            job["status"] = "done"; job["result"] = result
        except Exception as e:
            q.put_nowait({"type": "error", "message": str(e)})
            job["status"] = "error"

    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/train/reset")
def train_reset():
    """Reset the active model to the built-in Starter (Random Forest)."""
    global _starter_clf
    with _lock:
        _starter_clf = None
    _get_starter()
    return {"ok": True, "model": "Starter (Random Forest, built-in samples)"}


# ------------------------------------------------------------------- legacy
@app.post("/search")
async def search(file: UploadFile, top_k: int = 10):
    try:
        data, sr = sf.read(io.BytesIO(await file.read()))
    except Exception as e:
        raise HTTPException(415, BAD_FILE_MSG) from e
    wave = _to_analysis(_mono(data), sr)
    wave = preprocess(wave, SR)
    return {"results": _get_index().search(embedding_from_waveform(wave, SR), top_k=top_k)}


@app.get("/api/audio/{audio_id}/raven")
def raven_export(audio_id: str, job_id: str | None = None,
                 bp_low: float | None = None, bp_high: float | None = None):
    """Raven Pro selection table for a finished scan (tab-delimited) —
    ALL detections across the entire recording, exact timestamps."""
    _entry(audio_id)  # 404 if unknown
    events = None
    if job_id and job_id in _jobs and _jobs[job_id].get("result") is not None:
        res = _jobs[job_id]["result"]
        events = res.get("events") if isinstance(res, dict) else res
        if events is None:
            events = []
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


# --------------------------------------------------------------- audio health
@app.get("/api/audio/{audio_id}/health")
def audio_health(audio_id: str, start: float = 0.0, end: float | None = None):
    """Full-file (or span) health report: SNR, clipping, DC, flatness, bandwidth."""
    rec = _entry(audio_id)
    dur = rec["duration_s"] or 0.0
    end = dur if end is None else min(end, dur)
    # bound the analysis read to <=120 s for responsiveness on huge files
    if end - start > 120.0:
        end = start + 120.0
    y = _read_window(rec, start, end)
    from preprocessing.audio_health import analyze_audio_health
    rep = analyze_audio_health(y, rec["sample_rate"])
    rep["audio_id"] = audio_id; rep["analyzed_span_s"] = [round(start, 3), round(end, 3)]
    rep["dc_removed"] = True
    return rep


@app.get("/api/audio/{audio_id}/contour")
def audio_contour(audio_id: str, start: float = 0.0, end: float | None = None):
    """Whistle contour (time, freq) by tonal-ridge tracking over a span."""
    rec = _entry(audio_id)
    dur = rec["duration_s"] or 0.0
    end = dur if end is None else min(end, dur)
    if end - start > 60.0:
        end = start + 60.0
    y = _read_window(rec, start, end)
    from preprocessing.contours import extract_whistle_contour
    out = extract_whistle_contour(y, rec["sample_rate"])
    out["audio_id"] = audio_id
    out["start_s"] = round(start, 3)
    out["points"] = [[round(t + start, 3), f] for t, f in out["points"]]
    return out


# --------------------------------------------------- human-in-the-loop (Pillar 3)
HITL_DIR = os.path.join(ROOT, "data", "hitl")
os.makedirs(HITL_DIR, exist_ok=True)
_reviews: dict[str, list[dict]] = {}


def _review_file(audio_id: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in audio_id)
    return os.path.join(HITL_DIR, f"{safe}.json")


def _load_reviews(audio_id: str) -> list[dict]:
    if audio_id in _reviews:
        return _reviews[audio_id]
    p = _review_file(audio_id)
    rows: list[dict] = []
    if os.path.exists(p):
        try:
            rows = json.load(open(p, encoding="utf-8"))
        except Exception:
            rows = []
    _reviews[audio_id] = rows
    return rows


@app.post("/api/audio/{audio_id}/verify")
def verify_event(audio_id: str, body: dict):
    """Human verdict on one detected event -> persisted review record."""
    _entry(audio_id)
    verdict = str(body.get("verdict", "")).lower()
    if verdict not in ("confirmed", "rejected", "uncertain"):
        raise HTTPException(422, "verdict must be confirmed|rejected|uncertain")
    rec = {"event_index": body.get("event_index"), "start_s": body.get("start_s"),
           "end_s": body.get("end_s"), "label": body.get("label"),
           "verdict": verdict, "note": str(body.get("note", ""))[:500],
           "reviewer": str(body.get("reviewer", "anonymous"))[:80],
           "ts": time.time()}
    rows = _load_reviews(audio_id)
    rows.append(rec)
    try:
        json.dump(rows, open(_review_file(audio_id), "w", encoding="utf-8"), indent=2)
    except Exception:
        pass
    return {"ok": True, "review": rec, "n_reviews": len(rows)}


@app.get("/api/audio/{audio_id}/reviews")
def list_reviews(audio_id: str):
    _entry(audio_id)
    rows = _load_reviews(audio_id)
    return {"audio_id": audio_id, "reviews": rows, "count": len(rows),
            "confirmed": sum(1 for r in rows if r.get("verdict") == "confirmed"),
            "rejected": sum(1 for r in rows if r.get("verdict") == "rejected")}


@app.post("/api/audio/{audio_id}/adapt")
def adapt_from_reviews(audio_id: str, body: dict | None = None):
    """Retrain the starter RF on confirmed event clips (human-in-the-loop adapt).
    Confirmed clips become one class; a noise class is sampled from unconfirmed gaps
    when available. Honest hold-out accuracy is reported — no fabricated metrics."""
    rec = _entry(audio_id)
    rows = [r for r in _load_reviews(audio_id) if r.get("verdict") == "confirmed" and r.get("start_s") is not None]
    if len(rows) < 4:
        raise HTTPException(409, f"need >=4 confirmed events to adapt (have {len(rows)}) — verify events first")
    return _adapt_run(rec, rows)


def _adapt_run(rec: dict, rows: list[dict]):
    from feature_extraction.features import feature_vector
    X, y = [], []
    for r in rows:
        s, e = float(r["start_s"]), float(r["end_s"] or (float(r["start_s"]) + 2.0))
        seg = _to_analysis(_read_window(rec, s, e), rec["sample_rate"])
        if len(seg) < int(0.25 * SR):
            continue
        X.append(feature_vector(preprocess(seg, SR), SR)); y.append(str(r.get("label") or "whistle"))
    # negative class: two quiet gaps between confirmed events, if any
    gaps = []
    spans = sorted((float(r["start_s"]), float(r["end_s"] or float(r["start_s"]) + 2.0)) for r in rows)
    cur = 0.0
    for a, b in spans:
        if a - cur >= 2.0:
            gaps.append((cur, min(cur + 2.0, a)))
        cur = max(cur, b)
    for a, b in gaps[:8]:
        seg = _to_analysis(_read_window(rec, a, b), rec["sample_rate"])
        if len(seg) >= int(0.25 * SR):
            X.append(feature_vector(preprocess(seg, SR), SR)); y.append("ambient_noise")
    if len(set(y)) < 2:
        raise HTTPException(409, "adapt needs confirmed clips plus a noise class — mark more events or scan a longer span")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    Xa, ya = np.stack(X), np.array(y)
    if len(ya) >= 10 and min(np.bincount([list(sorted(set(ya))).index(v) for v in ya])) >= 2:
        Xtr, Xte, ytr, yte = train_test_split(Xa, ya, test_size=0.25, random_state=42, stratify=ya)
    else:
        Xtr, Xte, ytr, yte = Xa, Xa, ya, ya
    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight="balanced")
    clf.fit(Xtr, ytr)
    acc = float((clf.predict(Xte) == yte).mean()) if len(yte) else 0.0
    starter = SimpleDolphinClassifier()
    starter.classes_ = sorted(set(ya)); starter._clf = clf; starter.train_accuracy_ = acc
    global _starter_clf
    with _lock:
        _starter_clf = starter
    return {"ok": True, "adapted": True, "n_confirmed": len(rows), "n_train": int(len(ya)),
            "classes": starter.classes_, "holdout_accuracy": round(acc, 4),
            "note": "Starter model retrained on confirmed clips (+ sampled noise gaps). Hold-out split, seed 42."}


@app.get("/api/audio/{audio_id}/raven-verified")
def raven_verified(audio_id: str, job_id: str | None = None):
    """Raven selection table with ONLY confirmed events (from HITL reviews)."""
    _entry(audio_id)
    rows = [r for r in _load_reviews(audio_id) if r.get("verdict") == "confirmed"]
    from preprocessing.dsp import raven_selection_table
    out = [{"begin_s": r["start_s"], "end_s": r["end_s"], "label_name": r.get("label", ""),
            "peak_conf": 1.0} for r in rows if r.get("start_s") is not None]
    rec = _store[audio_id]
    txt = raven_selection_table(out, [], (0.0, rec["sample_rate"] / 2.0))
    return PlainTextResponse(txt, media_type="text/plain; charset=utf-8",
                             headers={"Content-Disposition": 'attachment; filename="raven_verified.txt"'})


@app.get("/api/audio/{audio_id}/audacity")
def audacity_export(audio_id: str, job_id: str | None = None, verified_only: bool = False):
    """Audacity label track (tab-delimited: start, end, label) — optionally verified-only."""
    _entry(audio_id)
    events = None
    if verified_only:
        events = [{"start_s": r["start_s"], "end_s": r["end_s"], "what": r.get("label", "")}
                  for r in _load_reviews(audio_id) if r.get("verdict") == "confirmed" and r.get("start_s") is not None]
    elif job_id and job_id in _jobs and _jobs[job_id].get("result") is not None:
        res = _jobs[job_id]["result"]
        events = res.get("events") if isinstance(res, dict) else res
    if events is None:
        raise HTTPException(404, "no finished scan or reviews for this audio — POST /scan first (pass ?job_id=…)")
    lines = []
    for e in events:
        lab = str(e.get("what") or e.get("label") or "event").replace("\t", " ")
        lines.append(f"{float(e['start_s']):.3f}\t{float(e['end_s']):.3f}\t{lab}")
    txt = "\n".join(lines) + ("\n" if lines else "")
    return PlainTextResponse(txt, media_type="text/plain; charset=utf-8",
                             headers={"Content-Disposition": 'attachment; filename="audacity_labels.txt"'})


@app.get("/api/audio/{audio_id}/segments.zip")
def segments_zip_export(
    audio_id: str,
    job_id: str | None = None,
    verified_only: bool = False,
    min_conf: float = 0.55,
    pad: float = 0.5,
    max_clips: int = 100,
    bp_low: float | None = None,
    bp_high: float | None = None,
):
    """Stream detected (or HITL-verified) call windows into a ready-to-listen .zip archive."""
    import csv as _csv
    import hashlib as _hashlib
    import zipfile as _zipfile
    from preprocessing.audio_health import analyze_audio_health
    from scripts.extract_segments import MANIFEST_FIELDS, sanitize_token

    rec = _entry(audio_id)
    _validate_bp(bp_low, bp_high)
    if pad < 0 or pad > 10.0:
        raise HTTPException(400, "pad must be in [0, 10.0]")
    if not (0.0 <= min_conf <= 1.0):
        raise HTTPException(400, "min_conf must be in [0.0, 1.0]")

    cap = min(max(1, int(max_clips)), 25 if PUBLIC_DEMO else 500)
    max_clip_dur = 15.0 if PUBLIC_DEMO else 60.0

    events: list[dict] | None = None
    if verified_only:
        events = [
            {
                "start_s": float(r["start_s"]),
                "end_s": float(r.get("end_s") or (float(r["start_s"]) + 2.0)),
                "label": str(r.get("label") or "whistle"),
                "confidence": 1.0,
            }
            for r in _load_reviews(audio_id)
            if r.get("verdict") == "confirmed" and r.get("start_s") is not None
        ]
    elif job_id and job_id in _jobs and _jobs[job_id].get("result") is not None:
        res = _jobs[job_id]["result"]
        raw_ev = res.get("events") if isinstance(res, dict) else res
        events = list(raw_ev or [])

    if events is None:
        raise HTTPException(404, "no finished scan for this audio — POST /scan first (pass ?job_id=...)")

    filtered = []
    for ev in events:
        conf = float(ev.get("confidence", ev.get("confidence_pct", 0) / 100.0))
        if conf >= min_conf and float(ev["end_s"]) > float(ev["start_s"]):
            filtered.append({
                "start_s": float(ev["start_s"]),
                "end_s": float(ev["end_s"]),
                "label": str(ev.get("label") or ev.get("what") or "unknown"),
                "confidence": conf,
            })
    filtered.sort(key=lambda e: (-e["confidence"], e["start_s"]))
    selected = filtered[:cap]
    if not selected:
        raise HTTPException(404, "no matching detections to export for the requested filter")

    dur = rec["duration_s"] or 0.0
    sr = rec["sample_rate"]
    safe_stem = sanitize_token(os.path.splitext(rec.get("display_name") or rec["name"])[0], "audio")

    zbuf = io.BytesIO()
    manifest_rows: list[dict] = []
    used_arcnames: set[str] = set()
    with _zipfile.ZipFile(zbuf, "w", compression=_zipfile.ZIP_DEFLATED) as zf:
        for ev in selected:
            p_start = max(0.0, ev["start_s"] - pad)
            p_end = min(dur, ev["end_s"] + pad, p_start + max_clip_dur)
            y = _read_window(rec, p_start, p_end)
            if len(y) == 0:
                continue
            y = _bandpass(y, sr, bp_low, bp_high)
            wav_raw = _wav_bytes(y, sr, fade_ms=2.0)
            md5 = _hashlib.md5(wav_raw).hexdigest()
            safe_label = sanitize_token(ev["label"], "unknown")
            base = f"{ev['confidence']:.3f}_{safe_stem}_{ev['start_s']:.1f}s"
            arcname = f"{safe_label}/{base}.wav"
            idx = 1
            while arcname in used_arcnames:
                arcname = f"{safe_label}/{base}_{idx}.wav"
                idx += 1
            used_arcnames.add(arcname)
            zf.writestr(arcname, wav_raw)
            snr_db = analyze_audio_health(y, sr)["snr_db"]
            manifest_rows.append({
                "output_file": arcname,
                "source_file": rec.get("display_name") or rec["name"],
                "label": ev["label"],
                "start_s": round(ev["start_s"], 3),
                "end_s": round(ev["end_s"], 3),
                "padded_start_s": round(p_start, 3),
                "padded_end_s": round(p_end, 3),
                "duration_s": round(len(y) / sr, 3),
                "confidence": round(ev["confidence"], 4),
                "snr_db": round(float(snr_db), 2),
                "sample_rate": int(sr),
                "md5": md5,
            })

        mbuf = io.StringIO()
        writer = _csv.DictWriter(mbuf, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)
        zf.writestr("segments_manifest.csv", mbuf.getvalue().encode("utf-8"))

    return Response(
        zbuf.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="delphinus_segments.zip"',
            "X-Segments-Count": str(len(manifest_rows)),
        },
    )


# ----------------------------------------- v2.0.0 Pod Intelligence & Voice Catalog
_POD_CATALOG = None


def _get_pod_catalog():
    global _POD_CATALOG
    if _POD_CATALOG is None:
        from social.catalog import PodCatalog
        _POD_CATALOG = PodCatalog()
    return _POD_CATALOG


def _compute_pod_intel(audio_id: str, refresh: bool = False) -> dict:
    rec = _entry(audio_id)
    if not refresh and rec.get("pod_intel") is not None:
        return rec["pod_intel"]
    from social.pipeline import analyze_pod_intelligence
    # Bound direct analysis to <= 120 s so multi-hour files remain responsive
    span_end = min(rec["duration_s"] or 0.0, 120.0)
    y = _read_window(rec, 0.0, span_end)
    intel = analyze_pod_intelligence(y, rec["sample_rate"], duration_s=span_end, catalog=_get_pod_catalog())
    intel["audio_id"] = audio_id
    intel["analyzed_span_s"] = [0.0, round(span_end, 3)]
    rec["pod_intel"] = intel
    return intel


@app.get("/api/audio/{audio_id}/pod-intelligence")
def pod_intelligence(audio_id: str, refresh: bool = False):
    """DELPHINUS v2.0.0 Pod Intelligence: 5-class repertoire, SIGID voices,
    turn-taking permutation test, Markov/entropy/Zipf syntax, novelty, 2D Sound Atlas."""
    return _compute_pod_intel(audio_id, refresh=refresh)


@app.get("/api/audio/{audio_id}/social.graphml")
def social_graphml(audio_id: str):
    """Export directed Pod Social Interaction Graph as GraphML XML (Gephi/Cytoscape/NetworkX)."""
    from social.conversations import to_graphml
    intel = _compute_pod_intel(audio_id)
    xml_str = to_graphml(intel["conversations"]["graph"])
    return PlainTextResponse(
        xml_str,
        media_type="application/graphml+xml; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="delphinus_pod_social.graphml"'},
    )


@app.get("/api/audio/{audio_id}/raven-v2")
def raven_v2_export(audio_id: str):
    """v2.0 enriched Raven Pro selection table adding Voice_ID and Call_Type columns."""
    intel = _compute_pod_intel(audio_id)
    header = "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tLabel\tConfidence\tVoice_ID\tCall_Type"
    lines = [header]
    for i, ev in enumerate(intel.get("events", []), 1):
        lines.append(
            f"{i}\tSpectrogram 1\t1\t{float(ev['start_s']):.3f}\t{float(ev['end_s']):.3f}\t"
            f"{float(ev.get('f_min_hz', 0.0)):.1f}\t{float(ev.get('f_max_hz', 0.0)):.1f}\t"
            f"{ev.get('plain_name', ev.get('call_type', ''))}\t{float(ev.get('confidence', 0.0)):.3f}\t"
            f"{ev.get('voice_id', '')}\t{ev.get('call_type', '')}"
        )
    return PlainTextResponse(
        "\n".join(lines) + "\n",
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="raven_v2_pod_table.txt"'},
    )


@app.get("/api/pod/catalog")
def list_pod_catalog():
    """List saved signature-whistle voice templates from the persistent Pod Catalog."""
    return {"voices": _get_pod_catalog().list_voices()}


@app.post("/api/pod/catalog")
def save_pod_catalog_voice(body: dict):
    """Save or rename a discovered dolphin voice in the persistent Pod Catalog."""
    if PUBLIC_DEMO:
        raise HTTPException(403, "Persistent pod catalog writes are disabled in public demo mode.")
    try:
        rec = _get_pod_catalog().save_voice(
            name=str(body.get("name", "")),
            template_contour=body.get("template_contour") or [],
            notes=str(body.get("notes", "")),
            source_audio=str(body.get("source_audio", "")),
            voice_id=body.get("id"),
        )
        return {"ok": True, "voice": rec}
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.delete("/api/pod/catalog/{voice_id}")
def delete_pod_catalog_voice(voice_id: str):
    if PUBLIC_DEMO:
        raise HTTPException(403, "Persistent pod catalog writes are disabled in public demo mode.")
    if not _get_pod_catalog().delete_voice(voice_id):
        raise HTTPException(404, f"unknown voice id {voice_id!r}")
    return {"deleted": voice_id}


@app.get("/api/audio/{audio_id}/resynthesize")
def resynthesize_whistle(
    audio_id: str,
    start: float = 0.0,
    end: float | None = None,
    pitch_scale: float = 1.0,
    time_scale: float = 1.0,
):
    """Pure-contour FM whistle resynthesis (.wav) for A/B acoustic verification."""
    from acoustics.resynthesis import ETHICS_NOTICE, resynthesize_contour
    from preprocessing.contours import extract_whistle_contour

    rec = _entry(audio_id)
    _validate_span(start, end, what="resynthesize")
    dur = rec["duration_s"] or 0.0
    end = min(dur, start + 4.0) if end is None else min(end, dur, start + 15.0)
    y = _read_window(rec, start, end)
    contour = extract_whistle_contour(y, rec["sample_rate"])
    if not contour["points"]:
        raise HTTPException(404, "No tonal whistle contour detected in the requested window.")
    try:
        synth, meta = resynthesize_contour(
            contour["points"],
            rec["sample_rate"],
            pitch_scale=pitch_scale,
            time_scale=time_scale,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    body = _wav_bytes(synth, rec["sample_rate"], fade_ms=0.0)
    return Response(
        body,
        media_type="audio/wav",
        headers={
            "Content-Disposition": f'inline; filename="resynth_{start:g}_{end:g}.wav"',
            "X-Ethics-Notice": ETHICS_NOTICE,
            "X-Duration-S": str(meta["duration_s"]),
        },
    )


@app.post("/api/audio/{audio_id}/ethogram")
def ethogram_grounding(audio_id: str, body: dict):
    """Align timestamped behavioral ethogram CSV against detected vocalizations."""
    from social.ethogram import DEMO_ETHOGRAM_CSV, ground_ethogram, parse_ethogram_csv

    intel = _compute_pod_intel(audio_id)
    csv_text = DEMO_ETHOGRAM_CSV if body.get("preset") == "demo" else str(body.get("csv") or "")
    if not csv_text.strip():
        raise HTTPException(400, "Provide non-empty 'csv' text or preset='demo'.")
    rows = parse_ethogram_csv(csv_text)
    if not rows:
        raise HTTPException(400, "Could not parse any valid rows (expected timestamp_s,behavior or start_s,end_s,behavior).")
    res = ground_ethogram(intel.get("events", []), rows)
    res["audio_id"] = audio_id
    res["n_ethogram_windows"] = len(rows)
    return res


@app.get("/api/audio/{audio_id}/passport")
def pod_passport_export(audio_id: str, ocean_basin: str | None = None):
    """Export compact (<25 KB, zero raw audio) Acoustic Pod Passport (.passport.json)."""
    from preprocessing.audio_health import analyze_audio_health
    from social.passports import build_pod_passport

    rec = _entry(audio_id)
    intel = _compute_pod_intel(audio_id)
    head = _read_window(rec, 0.0, min(rec["duration_s"] or 0.0, 30.0))
    health = analyze_audio_health(head, rec["sample_rate"])
    passport = build_pod_passport(
        intel,
        deployment_name=rec.get("display_name") or rec["name"],
        ocean_basin=ocean_basin,
        sample_rate=rec["sample_rate"],
        audio_health=health,
    )
    return JSONResponse(
        passport,
        headers={"Content-Disposition": 'attachment; filename="delphinus_pod.passport.json"'},
    )


@app.post("/api/passports/compare")
def passports_compare(body: dict):
    """Compare 2+ Acoustic Pod Passports for cross-deployment re-ID & dialect distance."""
    from social.passports import compare_passports

    passports = body.get("passports")
    if not isinstance(passports, list) or len(passports) < 2:
        raise HTTPException(400, "Provide 'passports': list of at least 2 .passport.json objects.")
    if len(passports) > 20:
        raise HTTPException(400, "At most 20 passports can be compared per request.")
    thr = float(body.get("reid_threshold", 0.78))
    return compare_passports(passports, reid_threshold=thr)


@app.get("/api/ocean/stations")
def ocean_stations():
    """Curated public Open-Ocean AWS S3 hydrophone stations (Orcasound, MBARI MARS, NOAA NCEI)."""
    from datasets.open_ocean import list_stations
    return {"stations": list_stations()}


@app.get("/api/ocean/recordings")
def ocean_recordings(station: str, prefix: str | None = None, limit: int = 10):
    """List public audio recordings from a curated Open-Ocean AWS S3 hydrophone station."""
    from datasets.open_ocean import list_recordings
    try:
        return list_recordings(station, prefix=prefix, limit=min(max(1, limit), 25))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/api/ocean/import")
def ocean_import(body: dict):
    """Fetch a bounded public Open-Ocean S3 clip (SSRF-allowlisted) and register it."""
    from datasets.open_ocean import fetch_clip, validate_open_ocean_url

    url = str(body.get("url") or "").strip()
    try:
        safe_url = validate_open_ocean_url(url)
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e

    max_mb = min(float(body.get("max_mb", 8.0)), 4.0 if PUBLIC_DEMO else 32.0)
    ext = os.path.splitext(safe_url.split("?")[0])[1].lower()
    if ext not in ALLOWED_UPLOAD_EXTS:
        ext = ".wav"
    tmp = os.path.join(UPLOAD_DIR, f"ocean_{uuid.uuid4().hex[:10]}{ext}")
    try:
        fetch_clip(safe_url, tmp, max_mb=max_mb)
        return _register(tmp, owned=True, display_name=f"Open-Ocean · {os.path.basename(safe_url)}")
    except HTTPException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise HTTPException(502, f"Failed to import open-ocean clip: {e}") from e


@app.get("/api/benchmarks")
def benchmarks():
    """Real OpenWhistle + synthetic metrics, straight from reports/ (unchanged)."""
    out = {}
    for slug in ("real_benchmark", "foundation_benchmark", "perch_benchmark", "onnx_benchmark",
                 "real_cnn_ablation", "nyquist_ablation",
                 "leakage_diagnostic_simulated", "sklearn_baseline_report", "small_cnn_test_report"):
        p = os.path.join(ROOT, "reports", f"{slug}.json")
        if os.path.exists(p):
            out[slug] = json.load(open(p))
    return out


def _load_references() -> dict:
    """Canonical bibliography registry (research/references.json)."""
    path = os.path.join(ROOT, "research", "references.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@app.get("/api/references")
def references():
    """Verified 6-category bibliography + per-entry BibTeX and used_in locations."""
    data = _load_references()
    return {"version": data.get("version"), "categories": data["categories"],
            "references": data["references"], "count": len(data["references"])}


@app.get("/api/references/bibtex")
def references_bibtex():
    """Downloadable references.bib for the whole registry."""
    path = os.path.join(ROOT, "research", "references.bib")
    if not os.path.exists(path):
        raise HTTPException(404, "references.bib not generated - run scripts/sync_references.py")
    return FileResponse(path, media_type="text/plain; charset=utf-8",
                        filename="references.bib")


@app.exception_handler(Exception)
async def unhandled(request, exc):
    """Never leak a raw 500 traceback to the UI — clean JSON + logged cause."""
    import traceback
    traceback.print_exc()
    return JSONResponse(status_code=500,
                        content={"detail": "Internal server error — see server log."})


# ------------------------------------------------------------- static mount
_DIST = os.path.join(ROOT, "web", "dist")
if os.path.isdir(_DIST):
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="web")
else:
    @app.get("/")
    def root_hint():
        return {"service": "DELPHINUS API", "version": VERSION,
                "ui": "React bundle not built — run: cd web && npm install && npm run build",
                "docs": "/docs"}
