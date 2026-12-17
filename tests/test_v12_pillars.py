"""DELPHINUS v1.2.0 pillar tests:
  - Pillar 1: Bulk Segment Slicer (scripts/extract_segments.py) + GET /api/audio/{id}/segments.zip
  - Pillar 2: ONNX FP32 export parity (<1e-4), INT8 quant smoke, dynamic time axes, batch_scan --runtime onnx
  - Pillar 3: Perch 2.0 ONNX mocked contract (zero network), CetaceanBackbone, OceanBasinFilter & API
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import zipfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _whistle_wav(sr: int = 22050, dur: float = 4.0, f0: float = 5500.0) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    freq = f0 + 1200.0 * np.sin(2.0 * np.pi * 1.2 * t)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    return (0.45 * np.sin(phase)).astype(np.float32)


# --------------------------------------------------------- Pillar 1: Segment Slicer
def test_extract_segments_jsonl_sorting_padding_and_manifest(tmp_path):
    from scripts.extract_segments import extract_segments, sanitize_token

    assert ".." not in sanitize_token("../../etc/passwd")
    assert "/" not in sanitize_token("a/b\\c")

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    wav_path = audio_dir / "rec_01.wav"
    sf.write(str(wav_path), _whistle_wav(dur=6.0), 22050)

    det_path = tmp_path / "scans.jsonl"
    row = {
        "path": str(wav_path),
        "events": [
            {"start_s": 0.5, "end_s": 1.5, "label": "whistle", "confidence": 0.72},
            {"start_s": 2.5, "end_s": 3.5, "label": "whistle", "confidence": 0.94},
            {"start_s": 4.0, "end_s": 5.0, "label": "whistle", "confidence": 0.40},  # below min_conf
        ],
    }
    det_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    out_dir = tmp_path / "segments"
    summary = extract_segments(
        str(det_path),
        str(audio_dir),
        str(out_dir),
        min_conf=0.60,
        pad=0.5,
        max_per_class=2,
        sort_by="confidence",
        bandpass_hz=(2000.0, 10000.0),
    )
    assert summary["extracted"] == 2
    assert summary["skipped"] == 0
    manifest_file = out_dir / "segments_manifest.csv"
    assert manifest_file.is_file()
    rows = list(csv.DictReader(open(manifest_file, encoding="utf-8")))
    assert len(rows) == 2
    # Highest confidence first
    assert float(rows[0]["confidence"]) >= float(rows[1]["confidence"])
    assert rows[0]["output_file"].startswith("whistle/0.940_")
    assert len(rows[0]["md5"]) == 32
    # Verify padded duration (~2.0 s for a 1.0 s detection + 0.5 s padding each side)
    assert 1.8 <= float(rows[0]["duration_s"]) <= 2.2
    assert (out_dir / rows[0]["output_file"]).is_file()


def test_extract_segments_raven_verified_only_and_corrupt_skip(tmp_path):
    from scripts.extract_segments import main as slicer_main

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    good_wav = audio_dir / "good.wav"
    bad_wav = audio_dir / "corrupt.wav"
    sf.write(str(good_wav), _whistle_wav(dur=4.0), 22050)
    bad_wav.write_bytes(b"NOT_A_VALID_WAV_HEADER")

    raven_path = tmp_path / "selections.txt"
    raven_path.write_text(
        "Selection\tBegin Time (s)\tEnd Time (s)\tLabel\tConfidence\tBegin File\tVerdict\n"
        "1\t0.5\t1.5\twhistle\t0.88\tgood.wav\tconfirmed\n"
        "2\t1.5\t2.5\twhistle\t0.91\tgood.wav\trejected\n"
        "3\t0.5\t1.5\twhistle\t0.85\tcorrupt.wav\tconfirmed\n"
        "4\t0.5\t1.5\twhistle\t0.85\tmissing.wav\tconfirmed\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_verified"
    rc = slicer_main([
        "--detections", str(raven_path),
        "--audio-dir", str(audio_dir),
        "--out", str(out_dir),
        "--verified-only",
        "--min-conf", "0.60",
    ])
    assert rc == 0
    rows = list(csv.DictReader(open(out_dir / "segments_manifest.csv", encoding="utf-8")))
    assert len(rows) == 1
    assert os.path.basename(rows[0]["source_file"]) == "good.wav"


def test_api_segments_zip_endpoint(tmp_path):
    from fastapi.testclient import TestClient
    from api.main import app

    c = TestClient(app)
    p = str(tmp_path / "clip.wav")
    sf.write(p, _whistle_wav(dur=3.5), 22050)
    rec = c.post("/api/audio/open-local", json={"path": p}).json()
    aid = rec["id"]

    # Confirm one HITL review and export verified-only segments.zip
    v = c.post(f"/api/audio/{aid}/verify", json={
        "verdict": "confirmed", "start_s": 0.5, "end_s": 2.0, "label": "whistle", "event_index": 0,
    })
    assert v.status_code == 200

    zresp = c.get(f"/api/audio/{aid}/segments.zip?verified_only=true&pad=0.25")
    assert zresp.status_code == 200
    assert zresp.headers["content-type"] == "application/zip"

    with zipfile.ZipFile(io.BytesIO(zresp.content)) as zf:
        names = zf.namelist()
        assert "segments_manifest.csv" in names
        wavs = [n for n in names if n.endswith(".wav")]
        assert len(wavs) == 1
        # Zero zip-slip check
        for n in names:
            assert not n.startswith("/") and ".." not in n
        data, sr = sf.read(io.BytesIO(zf.read(wavs[0])))
        assert sr == 22050 and len(data) > 0


# --------------------------------------------------------- Pillar 2: ONNX Runtime & Export
def test_onnx_export_fp32_parity_int8_and_dynamic_axes(tmp_path):
    from scripts.export_onnx import export_small_cnn
    from models.onnx_runtime import OnnxAcousticClassifier

    fp32_out = str(tmp_path / "small_cnn.onnx")
    res = export_small_cnn(
        None,
        fp32_out,
        opset=17,
        quantize="int8",
        verify_tol=1e-4,
    )
    assert res["max_abs_diff_fp32"] < 1e-4
    assert os.path.isfile(res["fp32_path"])
    assert os.path.isfile(res["fp32_meta"])
    assert os.path.isfile(res["int8_path"])
    assert res["int8_size_mb"] < res["fp32_size_mb"]

    clf = OnnxAcousticClassifier(res["fp32_path"], verify_sha256=True)
    rng = np.random.default_rng(0)
    for shape in [(1, 64, 48), (3, 64, 87), (2, 64, 130)]:
        probs = clf.predict_proba_logmel(rng.standard_normal(shape).astype(np.float32))
        assert probs.shape == (shape[0], 4)
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(shape[0]), atol=1e-4)

    int8_clf = OnnxAcousticClassifier(res["int8_path"], verify_sha256=True)
    p8 = int8_clf.predict_proba_logmel(rng.standard_normal((2, 64, 87)).astype(np.float32))
    assert p8.shape == (2, 4)
    np.testing.assert_allclose(p8.sum(axis=1), np.ones(2), atol=1e-4)


def test_batch_scan_onnx_runtime_and_basin(tmp_path):
    from scripts.export_onnx import export_small_cnn
    from scripts.batch_scan import main as batch_main

    onnx_path = str(tmp_path / "small_cnn.onnx")
    export_small_cnn(None, onnx_path, opset=17, quantize=None)

    audio_dir = tmp_path / "wavs"
    audio_dir.mkdir()
    sf.write(str(audio_dir / "w1.wav"), _whistle_wav(dur=3.0), 22050)

    out_jsonl = str(tmp_path / "scan.jsonl")
    rc = batch_main([
        str(audio_dir),
        "--out", out_jsonl,
        "--runtime", "onnx",
        "--onnx-path", onnx_path,
        "--basin", "north_atlantic",
        "--month", "7",
        "--threshold", "0.0",
    ])
    assert rc == 0
    rows = [json.loads(line) for line in open(out_jsonl, encoding="utf-8")]
    assert len(rows) == 1
    assert rows[0]["runtime"] == "onnx-cpu"
    assert rows[0]["basin"]["basin_id"] == "north_atlantic"
    assert rows[0]["basin"]["month"] == 7


# --------------------------------------------------------- Pillar 3: Perch 2.0 & Ocean Filter
class _MockNode:
    def __init__(self, name: str):
        self.name = name


class _MockPerchSession:
    """Zero-network deterministic mock matching `justinchuby/Perch-onnx` I/O contract."""

    def get_inputs(self):
        return [_MockNode("inputs")]

    def get_outputs(self):
        return [_MockNode("embedding"), _MockNode("spatial_embedding"), _MockNode("label")]

    def run(self, _output_names, feed):
        x = feed["inputs"]
        assert x.ndim == 2 and x.shape[1] == 160000 and x.dtype == np.float32
        b = x.shape[0]
        # Deterministic embedding derived from waveform energy so linear probe can separate classes
        rms = np.sqrt(np.mean(x ** 2, axis=1, keepdims=True) + 1e-8)
        emb = np.repeat(rms, 1536, axis=1).astype(np.float32)
        spatial = np.zeros((b, 16, 4, 1536), dtype=np.float32)
        logits = np.zeros((b, 14795), dtype=np.float32)
        return [emb, spatial, logits]


def test_perch_onnx_contract_mocked_zero_network():
    from models.perch_onnx import Perch2OnnxExtractor, prepare_perch_waveform
    from models.multispecies import Perch2OnnxProbeBackbone, list_backbones

    # Verify 96 kHz -> 32 kHz resampling and time_expand=2.0 produce exact 160,000 samples
    w96 = _whistle_wav(sr=96000, dur=2.0)
    p1 = prepare_perch_waveform(w96, 96000, time_expand=1.0)
    p2 = prepare_perch_waveform(w96, 96000, time_expand=2.0)
    assert p1.shape == (160000,) and p1.dtype == np.float32
    assert p2.shape == (160000,) and p2.dtype == np.float32

    ext = Perch2OnnxExtractor(session=_MockPerchSession())
    emb = ext.embed([w96, np.zeros(96000, dtype=np.float32)], native_sr=96000)
    assert emb.shape == (2, 1536) and emb.dtype == np.float32

    # Multi-species backbone linear head smoke test
    bb = Perch2OnnxProbeBackbone(session=_MockPerchSession())
    assert bb.available() is True
    waves = [w96, w96 * 0.9, np.zeros(48000, dtype=np.float32), np.zeros(48000, dtype=np.float32)]
    labels = ["Tursiops truncatus", "Tursiops truncatus", "noise", "noise"]
    fit_info = bb.fit_linear_head(waves, labels, native_sr=96000)
    assert fit_info["emb_dim"] == 1536
    probs = bb.predict_proba([w96], native_sr=96000)
    assert probs.shape == (1, 2)
    np.testing.assert_allclose(probs.sum(axis=1), [1.0], atol=1e-4)

    names = {b["name"] for b in list_backbones()}
    assert {"openwhistle_binary", "perch_2_onnx_probe", "google_multispecies_whale", "custom_multispecies"} <= names


def test_ocean_basin_filter_and_api_validation():
    from evaluation.ocean_filter import OceanBasinFilter
    from fastapi.testclient import TestClient
    from api.main import app

    bf = OceanBasinFilter()
    assert len(bf.list_basins()) == 7

    # Coordinate lookup: Mediterranean Sea vs Arctic
    med = bf.resolve_basin(lat=39.0, lon=14.0)
    assert med["id"] == "mediterranean"
    arc = bf.resolve_basin(lat=72.0, lon=10.0)
    assert arc["id"] == "arctic"

    # Soft vs hard prior filtering preserves raw_probs and renormalizes filtered_probs
    raw = {"Tursiops truncatus": 0.4, "Orcinus orca": 0.6}
    soft = bf.filter_probabilities(raw, basin="arctic", month=8, mode="soft")
    assert soft["raw_probs"] == raw
    assert abs(sum(soft["filtered_probs"].values()) - 1.0) < 1e-5
    assert soft["filtered_probs"]["Orcinus orca"] > soft["filtered_probs"]["Tursiops truncatus"]
    assert "Tursiops truncatus" in soft["flagged_out_of_range"]

    hard = bf.filter_probabilities(raw, basin="arctic", month=8, mode="hard")
    assert hard["filtered_probs"]["Tursiops truncatus"] == 0.0
    assert hard["filtered_probs"]["Orcinus orca"] == 1.0

    # API endpoints & invalid-basin 400 validation
    c = TestClient(app)
    h = c.get("/api/health").json()
    assert h["version"] == "1.2.0"
    assert h["runtime"] in ("onnx-cpu", "torch-cpu", "sklearn")
    assert h["basins_count"] == 7
    assert h["references_count"] >= 53

    bs = c.get("/api/basins").json()["basins"]
    assert len(bs) == 7

    ok = c.get("/api/basins/priors?basin=mediterranean&month=7")
    assert ok.status_code == 200
    assert "Tursiops truncatus" in ok.json()["expected_species"]

    bad_basin = c.get("/api/basins/priors?basin=atlantis")
    assert bad_basin.status_code == 400

    bad_month = c.get("/api/basins/priors?basin=mediterranean&month=13")
    assert bad_month.status_code == 400
