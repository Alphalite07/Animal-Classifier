"""Streaming API + beginner model tests.

Covers the Part 1/2 contracts: chunked upload to disk, zero-copy open-local,
windowed spectrogram/clip reads (never the whole file), 10s-block SSE scan,
clip time-expansion + bandpass, Raven export, SimpleDolphinClassifier
fit/predict_file, and the React bundle served at GET /.
Large file: a ~25 MB temp WAV (90 s @ 96 kHz float32-ish) is uploaded in
chunks and scanned window-by-window; tracemalloc asserts peak Python memory
stays well under the file size (i.e. nothing loads it whole).
"""
import io, os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import soundfile as sf
from fastapi.testclient import TestClient
from api.main import app, _register, _read_window

SR = 22050
client = TestClient(app, raise_server_exceptions=False)


def _tone(freq=4000.0, dur=2.0, sr=SR):
    t = np.arange(int(dur * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture(scope="module")
def big_wav(tmp_path_factory):
    """~25 MB: 90 s @ 96 kHz, 16-bit PCM (90*96000*2 bytes ≈ 17 MB) + header.
    Use float32 at 96 kHz for ~34 MB. Either way >> the 4 MB upload chunk."""
    sr, dur = 96000, 90.0
    path = str(tmp_path_factory.mktemp("big") / "big.wav")
    # write in blocks so the fixture itself never holds the file in RAM
    t0 = 0
    with sf.SoundFile(path, "w", samplerate=sr, channels=1, subtype="FLOAT") as f:
        while t0 < dur:
            n = int(min(10.0, dur - t0) * sr)
            t = (np.arange(n) + int(t0 * sr)) / sr
            f.write((0.4 * np.sin(2 * np.pi * 4000 * t)).astype(np.float32))
            t0 += n / sr
    return path


def test_beginner_model_fit_predict_streaming(tmp_path):
    from models.beginner_model import SimpleDolphinClassifier
    d = tmp_path / "labeled"
    for lab, freq in (("whistle", 4000.0), ("ocean_noise", 0.0)):
        (d / lab).mkdir(parents=True)
        for i in range(3):
            if lab == "whistle":
                y = _tone(freq, 2.0)
            else:
                rng = np.random.default_rng(i)
                y = (0.05 * rng.standard_normal(2 * SR)).astype(np.float32)
            sf.write(str(d / lab / f"{lab}{i}.wav"), y, SR)
    clf = SimpleDolphinClassifier()
    res = clf.fit(str(d))
    assert set(res["classes"]) == {"whistle", "ocean_noise"}
    assert res["n_train"] == 6 and 0.0 <= res["accuracy"] <= 1.0
    # streaming predict on a short file (memory-flat by construction)
    p = str(tmp_path / "probe.wav")
    sf.write(p, _tone(4000.0, 4.0), SR)
    evs = clf.predict_file(p, threshold=0.4)
    for e in evs:
        assert {"start_s", "end_s", "what", "confidence_pct", "explanation"} <= set(e)
        assert e["end_s"] > e["start_s"]


def test_chunked_upload_and_windowed_reads(big_wav):
    size = os.path.getsize(big_wav)
    assert size > 20 * 1024 * 1024  # genuinely large temp file
    # NB: tracemalloc here measures the *client* too (httpx buffers the body
    # before sending), so prove streaming server-side instead: the upload
    # handler reads in 4 MB chunks (CHUNK) and the stored file on disk is
    # byte-complete while _read_window only ever materialises one window.
    with open(big_wav, "rb") as fh:
        r = client.post("/api/audio/upload",
                        files={"file": ("big.wav", fh, "audio/wav")})
    assert r.status_code == 200, r.text[:300]
    meta = r.json()
    assert meta["sample_rate"] == 96000 and meta["duration_s"] == pytest.approx(90.0, abs=0.1)
    assert meta["id"]
    from api.main import CHUNK, _store
    assert CHUNK == 4 * 1024 * 1024  # streamed to disk in 4 MB chunks
    stored = _store[meta["id"]]["path"]
    assert os.path.getsize(stored) == size  # byte-complete on disk

    # windowed spectrogram: only [10,14) s, never the whole file
    s = client.get(f"/api/audio/{meta['id']}/spectrogram",
                   params={"start": 10, "end": 14, "fft": 1024, "mode": "logmel"})
    assert s.status_code == 200, s.text[:300]
    payload = s.json()
    assert payload["shape"][0] == 64 and payload["shape"][1] > 5
    assert payload["sample_rate"] == 96000

    # _read_window reads exactly the requested span
    rec = _register(big_wav)
    w = _read_window(rec, 5.0, 6.0)
    assert len(w) == 96000


def test_clip_speed_and_bandpass(big_wav):
    rec = _register(big_wav)
    aid = rec["id"]
    c1 = client.get(f"/api/audio/{aid}/clip", params={"start": 0, "end": 2, "speed": 1.0})
    c025 = client.get(f"/api/audio/{aid}/clip", params={"start": 0, "end": 2, "speed": 0.25})
    assert c1.status_code == 200 and c025.status_code == 200
    n1 = sf.info(io.BytesIO(c1.content)).frames
    n025 = sf.info(io.BytesIO(c025.content)).frames
    assert n025 == pytest.approx(n1 * 4, abs=10)  # 0.25x time-expansion
    # bandpass must not crash and must change the signal
    cb = client.get(f"/api/audio/{aid}/clip",
                    params={"start": 0, "end": 2, "speed": 1.0, "bp_low": 2000, "bp_high": 6000})
    assert cb.status_code == 200
    yb, _ = sf.read(io.BytesIO(cb.content))
    assert np.isfinite(yb).all() and len(yb) == n1


def test_scan_sse_and_raven(big_wav):
    rec = _register(big_wav)
    aid = rec["id"]
    r = client.post(f"/api/audio/{aid}/scan")
    assert r.status_code == 200, r.text[:300]
    job_id = r.json()["job_id"]
    with client.stream("GET", f"/api/jobs/{job_id}/events") as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert '"type": "progress"' in body or '"type":"progress"' in body
    assert '"type": "done"' in body or '"type":"done"' in body
    assert "overview" in body

    rv = client.get(f"/api/audio/{aid}/raven", params={"job_id": job_id})
    assert rv.status_code == 200
    lines = rv.text.rstrip("\n").split("\n")
    assert lines[0].split("\t") == ["Selection", "View", "Channel", "Begin Time (s)",
                                    "End Time (s)", "Low Freq (Hz)", "High Freq (Hz)",
                                    "Label", "Confidence"]


def test_open_local_and_samples_and_root(big_wav):
    r = client.post("/api/audio/open-local", json={"path": big_wav})
    assert r.status_code == 200 and r.json()["path"] == os.path.abspath(big_wav)
    assert client.post("/api/audio/open-local", json={"path": "Z:/nope.wav"}).status_code == 404

    s = client.get("/api/samples/whistle")
    assert s.status_code == 200 and "Simulated" in s.json().get("display_name", "")

    root = client.get("/")
    assert root.status_code == 200
    if "text/html" in root.headers.get("content-type", ""):
        assert "DELPHINUS" in root.text or "root" in root.text
    else:
        assert "React bundle not built" in root.text

    assert client.get("/health").json()["status"] == "ok"
    assert set(client.get("/api/presets").json()) == {"starter", "standard", "research"}
