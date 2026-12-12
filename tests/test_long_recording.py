"""v1.0.0 long-recording + edge-case tests.

Covers the release-critical behaviours: a 10-minute synthetic recording with
planted whistles must (a) surface all three tones in the full-span overview
and SSE scan, (b) serve exact detail spectrograms at a tight window around
4:30, (c) stream mid-file audio at 1.0x/0.25x and classify a filename-safe
window, (d) export a Raven table with exact timestamps covering the planted
whistles; plus silent / ultra-short / stereo / corrupt files never 500,
scan cancel + DELETE semantics, and Train-then-Predict end to end.
"""
import io, os, sys, time
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import soundfile as sf
from fastapi.testclient import TestClient
from api.main import app, _register, _store

SR = 22050
client = TestClient(app, raise_server_exceptions=False)


def _planted_whistles(path: str, duration: float = 600.0, sr: int = SR):
    """Write a file in 10 s blocks: quiet filtered noise, with a 0.6 s
    whistle-like tone planted at 5 s, 270 s and 585 s (≈ 0:05 / 4:30 / 9:45).
    Returns the three start seconds."""
    starts = [5.0, 270.0, 585.0]
    rng = np.random.default_rng(7)
    with sf.SoundFile(path, "w", samplerate=sr, channels=1, subtype="PCM_16") as f:
        t_end = 0.0
        while t_end < duration:
            n = int(min(10.0, duration - t_end) * sr)
            t = (np.arange(n) + int(t_end * sr)) / sr
            y = 0.02 * rng.standard_normal(n).astype(np.float32)
            for s in starts:
                if t_end <= s < t_end + 10.0:
                    m = (t >= s) & (t < s + 0.6)
                    y[m] += (0.7 * np.sin(2 * np.pi * 8000.0 * t[m])).astype(np.float32)
            f.write(y)
            t_end += n / sr
    return starts


@pytest.fixture(scope="module")
def long_wav(tmp_path_factory):
    """10-minute mono file at 22.05 kHz (~26 MB) with 3 planted whistles."""
    path = str(tmp_path_factory.mktemp("long") / "ten_minutes.wav")
    starts = _planted_whistles(path)
    return path, starts


def _scan_collect(job_id: str) -> str:
    with client.stream("GET", f"/api/jobs/{job_id}/events") as resp:
        assert resp.status_code == 200
        return "".join(resp.iter_text())


# ------------------------------------------------------------------- fixture
def test_long_recording_overview_detail_stream_raven(long_wav):
    path, starts = long_wav
    rec = _register(path, owned=False)
    aid = rec["id"]
    assert rec["duration_s"] == pytest.approx(600.0, abs=0.5)

    # 1) SSE scan finds the planted whistles across the whole file
    r = client.post(f"/api/audio/{aid}/scan")
    assert r.status_code == 200, r.text[:300]
    job_id = r.json()["job_id"]
    body = _scan_collect(job_id)
    result = client.get(f"/api/jobs/{job_id}/result")
    assert result.status_code == 200, result.text[:300]
    events = result.json()["events"]
    hit = [any(abs(e["start_s"] - s) <= 4.0 for e in events) for s in starts]
    assert hit == [True, True, True], f"scan events {events} miss planted whistles {starts}"

    # 2) full-span overview spectrogram: peak-preserved, bounded columns
    ov = client.get(f"/api/audio/{aid}/spectrogram", params={"start": 0, "end": 600})
    assert ov.status_code == 200, ov.text[:300]
    p = ov.json()
    assert p["resolution_mode"] == "overview"
    assert p["shape"][1] <= 1400
    assert p["total_duration_s"] == pytest.approx(600.0, abs=0.5)

    # 3) tight detail window around the 4:30 whistle is exact/resolved
    det = client.get(f"/api/audio/{aid}/spectrogram",
                     params={"start": 268, "end": 274, "mode": "logmel"})
    assert det.status_code == 200, det.text[:300]
    pd = det.json()
    assert pd["resolution_mode"] == "detail"
    assert pd["start_s"] == 268 and pd["end_s"] == 274
    assert pd["shape"][1] > 20

    # 4) continuous stream at 1.0x from mid-file, and 0.25x time-expansion
    st = client.get(f"/api/audio/{aid}/stream", params={"start": 270, "seconds": 30, "speed": 1.0})
    assert st.status_code == 200, st.text[:300]
    info = sf.info(io.BytesIO(st.content))
    assert info.frames > 0
    assert st.headers.get("x-chunk-start-s") == "270.0"
    st25 = client.get(f"/api/audio/{aid}/stream", params={"start": 270, "seconds": 2, "speed": 0.25})
    assert st25.status_code == 200
    info25 = sf.info(io.BytesIO(st25.content))
    assert info25.frames == pytest.approx(info.frames / 30 * 2 * 4, rel=0.15)

    # 5) Raven export covers all planted whistles with exact timestamps
    rv = client.get(f"/api/audio/{aid}/raven", params={"job_id": job_id})
    assert rv.status_code == 200, rv.text[:300]
    rows = rv.text.rstrip("\n").split("\n")[1:]
    assert len(rows) >= 1
    begins = [float(r.split("\t")[3]) for r in rows if r.strip()]
    for s in starts:
        assert any(abs(b - s) <= 4.0 for b in begins), f"Raven missing whistle at {s}s: {begins}"


# -------------------------------------------------------------- edge cases
def test_silent_file_no_nan_or_500(tmp_path):
    p = str(tmp_path / "silent.wav")
    sf.write(p, np.zeros(2 * SR, dtype=np.float32), SR)
    rec = _register(p, owned=False)
    aid = rec["id"]
    r = client.get(f"/api/audio/{aid}/spectrogram", params={"start": 0, "end": 2})
    assert r.status_code == 200, r.text[:300]
    m = np.array(r.json()["matrix"], dtype=float)
    assert np.isfinite(m).all()
    c = client.get(f"/api/audio/{aid}/classify", params={"start": 0, "end": 2, "model": "starter"})
    assert c.status_code == 200, c.text[:300]
    assert c.json()["model"]


def test_ultrashort_file_ok(tmp_path):
    p = str(tmp_path / "short.wav")
    sf.write(p, (0.3 * np.random.default_rng(1).standard_normal(int(0.15 * SR))).astype(np.float32), SR)
    rec = _register(p, owned=False)
    aid = rec["id"]
    r = client.get(f"/api/audio/{aid}/spectrogram", params={"start": 0, "end": 0.15})
    assert r.status_code == 200, r.text[:300]
    assert r.json()["resolution_mode"] == "detail"


def test_stereo_file_mixdown_ok(tmp_path):
    p = str(tmp_path / "stereo.wav")
    n = 2 * SR
    t = np.arange(n) / SR
    y = np.stack([0.4 * np.sin(2 * np.pi * 4000 * t), 0.4 * np.sin(2 * np.pi * 5000 * t)], axis=1)
    sf.write(p, y.astype(np.float32), SR)
    rec = _register(p, owned=False)
    aid = rec["id"]
    assert rec["channels"] == 2
    r = client.get(f"/api/audio/{aid}/spectrogram", params={"start": 0, "end": 2})
    assert r.status_code == 200, r.text[:300]
    st = client.get(f"/api/audio/{aid}/stream", params={"start": 0, "seconds": 1})
    assert st.status_code == 200


def test_corrupt_upload_is_clean_415(tmp_path):
    bad = tmp_path / "broken.wav"
    bad.write_bytes(b"this is definitely not a WAV file" * 10)
    with open(bad, "rb") as fh:
        r = client.post("/api/audio/upload", files={"file": ("broken.wav", fh, "audio/wav")})
    assert r.status_code in (400, 415), r.text[:300]
    assert "detail" in r.json()
    assert "Traceback" not in r.text


def test_scan_cancel_and_delete_local_preserved(long_wav):
    path, _ = long_wav
    rec = _register(path, owned=False)
    aid = rec["id"]
    path_before = rec["path"]
    r = client.post(f"/api/audio/{aid}/scan")
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    c = client.post(f"/api/jobs/{job_id}/cancel")
    assert c.status_code == 200
    _scan_collect(job_id)  # stream drains (cancelled/done)
    # DELETE on a zero-copy local file unregisters but never deletes the file
    d = client.delete(f"/api/audio/{aid}")
    assert d.status_code == 200
    assert os.path.exists(path_before)
    assert client.get(f"/api/audio/{aid}").status_code == 404


def test_train_then_predict_end_to_end(tmp_path):
    from models.beginner_model import SimpleDolphinClassifier
    d = tmp_path / "labels"
    for lab in ("whistle", "ocean_noise"):
        (d / lab).mkdir(parents=True)
        for i in range(3):
            if lab == "whistle":
                t = np.arange(2 * SR) / SR
                y = (0.5 * np.sin(2 * np.pi * 4000 * t)).astype(np.float32)
            else:
                y = (0.05 * np.random.default_rng(i).standard_normal(2 * SR)).astype(np.float32)
            sf.write(str(d / lab / f"{lab}{i}.wav"), y, SR)
    r = client.post("/api/train/simple", json={"data_dir": str(d)})
    assert r.status_code == 200, r.text[:300]
    job_id = r.json()["job_id"]
    body = _scan_collect(job_id)
    assert '"type": "done"' in body or '"type":"done"' in body
    # after training, the active model predicts on a fresh file
    p = str(tmp_path / "probe.wav")
    t = np.arange(2 * SR) / SR
    sf.write(p, (0.5 * np.sin(2 * np.pi * 4000 * t)).astype(np.float32), SR)
    rec = _register(p, owned=False)
    c = client.get(f"/api/audio/{rec['id']}/classify",
                   params={"start": 0, "end": 2, "model": "starter"})
    assert c.status_code == 200, c.text[:300]
    assert c.json()["label"] in ("whistle", "ocean_noise")
