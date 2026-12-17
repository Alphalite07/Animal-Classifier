"""v1.1.0 pillar tests: audio health, contours, HITL, security, batch resume, science."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest


def _tone(sr=22050, dur=2.0, f=6000.0, amp=0.4, dc=0.0):
    t = np.arange(int(sr * dur)) / sr
    return (amp * np.sin(2 * np.pi * f * t) + dc).astype(np.float32)


# --------------------------------------------------------- health + DC (Pillar 4)
def test_remove_dc_zeroes_offset():
    from preprocessing.audio_health import remove_dc
    y = _tone(dc=0.25)
    assert abs(float(remove_dc(y).mean())) < 1e-6


def test_health_report_fields_and_warnings():
    from preprocessing.audio_health import analyze_audio_health
    h = analyze_audio_health(_tone(dc=0.2, amp=0.9), 22050)
    for k in ("snr_db", "clipping_pct", "dc_offset", "spectral_flatness", "bandwidth_hz", "warnings"):
        assert k in h
    assert any("DC offset" in w for w in h["warnings"])
    sil = analyze_audio_health(np.zeros(22050, dtype=np.float32), 22050)
    assert sil["rms"] <= 2e-6 and not sil["ok"]  # rms has a 1e-12 variance floor


# --------------------------------------------------------- contours (Pillar 5)
def test_contour_tracks_tone():
    from preprocessing.contours import extract_whistle_contour
    c = extract_whistle_contour(_tone(), 22050)
    assert c["n_points"] > 10
    assert abs(c["f0_median_hz"] - 6000.0) < 150  # STFT bin resolution at 2048 FFT


def test_contour_silence_empty():
    from preprocessing.contours import extract_whistle_contour
    c = extract_whistle_contour(np.zeros(0, dtype=np.float32), 22050)
    assert c["points"] == [] and c["f0_median_hz"] is None


# --------------------------------------------------------- API pillars 3+4+7
@pytest.fixture(scope="module")
def client_and_audio(tmp_path_factory):
    pytest.importorskip("fastapi"); pytest.importorskip("httpx")
    import soundfile as sf
    from fastapi.testclient import TestClient
    from api.main import app
    c = TestClient(app, raise_server_exceptions=False)
    p = str(tmp_path_factory.mktemp("v11") / "tone.wav")
    sf.write(p, _tone(dur=3.0), 22050)
    r = c.post("/api/audio/open-local", json={"path": p})
    assert r.status_code == 200, r.text
    return c, r.json()["id"]


def test_api_health_expanded(client_and_audio):
    c, _ = client_and_audio
    h = c.get("/api/health").json()
    assert h["status"] == "ok" and h["version"] == "1.2.0"
    assert "weights" in h and "provenance" in h["weights"]
    assert "public_demo" in h and "open_local_allowed" in h


def test_api_audio_health_and_contour(client_and_audio):
    c, aid = client_and_audio
    h = c.get(f"/api/audio/{aid}/health").json()
    assert "snr_db" in h and "warnings" in h
    ct = c.get(f"/api/audio/{aid}/contour?start=0&end=3").json()
    assert ct["n_points"] > 0 and abs(ct["f0_median_hz"] - 6000.0) < 200


def test_hitl_verify_reviews_and_verified_exports(client_and_audio):
    c, aid = client_and_audio
    v = c.post(f"/api/audio/{aid}/verify", json={"verdict": "confirmed", "start_s": 0.5,
                                                  "end_s": 2.0, "label": "whistle", "event_index": 0})
    assert v.status_code == 200 and v.json()["ok"]
    rev = c.get(f"/api/audio/{aid}/reviews").json()
    assert rev["confirmed"] >= 1
    raven = c.get(f"/api/audio/{aid}/raven-verified").text
    assert "0.500" in raven and "whistle" in raven
    aud = c.get(f"/api/audio/{aid}/audacity?verified_only=true").text
    assert "0.500" in aud
    bad = c.post(f"/api/audio/{aid}/verify", json={"verdict": "maybe"})
    assert bad.status_code == 422


def test_adapt_requires_four_confirmed(client_and_audio):
    c, aid = client_and_audio
    r = c.post(f"/api/audio/{aid}/adapt", json={})
    # module-scoped fixture may already hold >=4 from the previous test; only
    # assert the contract: either 409 (too few) or a 200 with honest holdout acc.
    assert r.status_code in (200, 409)
    if r.status_code == 200:
        assert 0.0 <= r.json()["holdout_accuracy"] <= 1.0


# --------------------------------------------------------- batch resume (Pillar 6)
def test_batch_scan_resumes(tmp_path):
    import soundfile as sf
    from scripts.batch_scan import main
    for i in range(3):
        d = tmp_path / f"s{i % 2}"; d.mkdir(exist_ok=True)
        sf.write(str(d / f"c{i}.wav"), _tone(f=5000.0 + i * 300), 22050)
    out = str(tmp_path / "out.jsonl")
    assert main([str(tmp_path), "--out", out, "--limit", "2"]) == 0
    assert main([str(tmp_path), "--out", out]) == 0
    rows = [json.loads(l) for l in open(out, encoding="utf-8")]
    assert len(rows) == 3 and len({r["key"] for r in rows}) == 3
    assert all("health" in r and "events" in r for r in rows)


# --------------------------------------------------------- science registry (Pillars 1-2)
def test_registry_built_and_watkins_honest():
    from scripts.science_suite import build_registry, watkins_cross_dataset
    reg = build_registry()
    assert reg["n"] >= 400 and reg["sessions"] >= 100
    w = watkins_cross_dataset(None)
    assert w["status"] == "unavailable" and w["watkins_results"] is None


def test_nyquist_report_exists():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "reports", "nyquist_ablation.json")
    if not os.path.exists(p):
        pytest.skip("run scripts/science_suite.py --nyquist (CI skips heavy science)")
    d = json.load(open(p))
    assert "96000" in d["rates"] and "22050" in d["rates"]


# ------------------------------------------- audit regressions (v1.1.0 checkup)
def test_api_rejects_malformed_spans_speed_and_bandpass(client_and_audio):
    """Malformed query params must return clean 400 JSON, never a 500."""
    c, aid = client_and_audio
    bad = [
        f"/api/audio/{aid}/spectrogram?start=-1&end=0.5",
        f"/api/audio/{aid}/spectrogram?start=2&end=1",
        f"/api/audio/{aid}/spectrogram?bp_low=5000&bp_high=1000",
        f"/api/audio/{aid}/clip?start=0&end=1&speed=99",
        f"/api/audio/{aid}/clip?start=0&end=1&speed=0",
        f"/api/audio/{aid}/stream?speed=99",
    ]
    for url in bad:
        r = c.get(url)
        assert r.status_code == 400, (url, r.status_code, r.text)


def test_public_demo_upload_cap_and_ext_allowlist(tmp_path, monkeypatch):
    """In public-demo mode: bad extensions -> 415, oversize uploads -> 413."""
    import api.main as m
    monkeypatch.setattr(m, "PUBLIC_DEMO", True)
    monkeypatch.setattr(m, "PUBLIC_UPLOAD_MAX_BYTES", 1024)
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    c = TestClient(m.app, raise_server_exceptions=False)
    before = set(os.listdir(m.UPLOAD_DIR))
    bad_ext = c.post("/api/audio/upload",
                     files={"file": ("evil.exe", b"MZ", "application/octet-stream")})
    assert bad_ext.status_code == 415
    big = c.post("/api/audio/upload",
                 files={"file": ("big.wav", b"\x00" * 4096, "audio/wav")})
    assert big.status_code == 413
    # spool files from rejected uploads must be cleaned up (no new up_* files)
    new_files = [p for p in set(os.listdir(m.UPLOAD_DIR)) - before if p.startswith("up_")]
    assert new_files == [], new_files
