"""DELPHINUS v2.0.0 Pod Intelligence & Communication Math Invariant Tests.

Verifies:
  1. 5-class acoustic repertoire physics (tonal_whistle, burst_pulse, feeding_buzz,
     click_train, overlapping_chorus)
  2. Sakoe–Chiba DTW symmetry & self-zero; SIGID 3+ bout criterion; N=0/1 safety
  3. Turn-taking permutation null test: p < 0.05 on synchronous pairs, p >= 0.05 on sparse independent calls
  4. Bioacoustic syntax: Markov row sums == 1.0, 0 <= H2 <= H1 <= log2(K),
     H=0 on constant sequence, H=log2(K) on uniform sequence
  5. 2D PCA Sound Atlas finite coordinates for N = 0, 1, 2, 20
  6. GraphML XML validity via ElementTree
  7. Persistent Pod Catalog save / match / delete
  8. v2.0 API endpoints (/pod-intelligence, /social.graphml, /raven-v2, /api/pod/catalog, pod_dialogue sample)
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _make_whistle(sr: int = 48000, dur: float = 0.7, f0: float = 6000.0, f1: float = 13000.0) -> np.ndarray:
    n = int(sr * dur)
    u = np.linspace(0.0, 1.0, n)
    f = f0 + (f1 - f0) * u
    phase = 2.0 * np.pi * np.cumsum(f) / sr
    env = np.sin(np.pi * u) ** 0.7
    return (0.45 * env * np.sin(phase)).astype(np.float32)


def _make_clicks(sr: int = 48000, icis_s: list[float] | np.ndarray = (0.045,) * 12) -> np.ndarray:
    total = float(np.sum(icis_s)) + 0.15
    y = np.zeros(int(sr * total), dtype=np.float32)
    click_n = max(8, int(0.001 * sr))
    t = 0.05
    for ici in icis_s:
        c0 = int(t * sr)
        c1 = min(len(y), c0 + click_n)
        k = c1 - c0
        if k > 0:
            u = np.linspace(-2.0, 2.0, k)
            y[c0:c1] += (0.7 * np.exp(-0.5 * u * u) * np.sin(2.0 * np.pi * 14000.0 * np.arange(k) / sr)).astype(np.float32)
        t += float(ici)
    return y


# --------------------------------------------------------- 1. 5-Class Repertoire Physics
def test_five_class_repertoire_classification():
    from acoustics.repertoire import classify_call_window

    sr = 48000
    w = _make_whistle(sr, 0.7, 6000.0, 13000.0)
    assert classify_call_window(w, sr)["call_type"] == "tonal_whistle"

    # Overlapping chorus: two simultaneous non-harmonic whistles (5.5->8.5 kHz and 13.5->10.5 kHz)
    w2 = _make_whistle(sr, 0.7, 13500.0, 10500.0)
    chorus = np.clip(0.5 * w + 0.5 * w2, -1.0, 1.0).astype(np.float32)
    c_res = classify_call_window(chorus, sr)
    assert c_res["call_type"] == "overlapping_chorus"
    assert c_res["overlap_count"] >= 2

    # Burst pulse: 4 ms ICI (250 pulses/s)
    bp = _make_clicks(sr, [0.004] * 120)
    bp_res = classify_call_window(bp, sr)
    assert bp_res["call_type"] == "burst_pulse"
    assert bp_res["ici_median_ms"] is not None and bp_res["ici_median_ms"] < 10.0

    # Feeding buzz: accelerating ICI 45 ms -> 6 ms
    buzz = _make_clicks(sr, np.linspace(0.045, 0.006, 26))
    bz_res = classify_call_window(buzz, sr)
    assert bz_res["call_type"] == "feeding_buzz"
    assert bz_res["ici_slope"] < 0.0

    # Steady click train: 55 ms ICI
    ct = _make_clicks(sr, [0.055] * 14)
    ct_res = classify_call_window(ct, sr)
    assert ct_res["call_type"] == "click_train"
    assert ct_res["scope_note"] and "not literal translation" in ct_res["scope_note"].lower()


# --------------------------------------------------------- 2. DTW & SIGID Invariants
def test_dtw_symmetry_self_zero_and_sigid_bout():
    from social.sigid import discover_signature_whistles, normalize_contour, sakoe_chiba_dtw

    c1 = normalize_contour([[0.0, 6000.0], [0.5, 11000.0], [1.0, 14000.0]])
    c2 = normalize_contour([[0.0, 14000.0], [0.5, 9000.0], [1.0, 6000.0]])
    assert sakoe_chiba_dtw(c1, c1) == 0.0
    assert abs(sakoe_chiba_dtw(c1, c2) - sakoe_chiba_dtw(c2, c1)) < 1e-12
    assert sakoe_chiba_dtw(c1, c2) > 0.1

    # N = 0 and N = 1 safety
    assert discover_signature_whistles([])["n_whistles_analyzed"] == 0
    one = [{"id": "e0", "call_type": "tonal_whistle", "start_s": 0.5, "end_s": 1.2, "contour": [[0.5, 7000], [1.0, 12000]]}]
    assert discover_signature_whistles(one)["n_whistles_analyzed"] == 1

    # 3 planted stereotyped whistles at 2.5 s spacing -> SIGID Candidate Signature Whistle
    events = [
        {"id": f"e{i}", "call_type": "tonal_whistle", "start_s": 1.0 + i * 2.5, "end_s": 1.6 + i * 2.5,
         "contour": [[0.0, 6000.0], [0.3, 9500.0], [0.6, 13000.0]]}
        for i in range(4)
    ]
    res = discover_signature_whistles(events)
    assert res["n_signature_candidates"] >= 1
    assert res["voices"][0]["is_sigid"] is True
    assert "SIGID" in res["voices"][0]["status"]


# --------------------------------------------------------- 3. Permutation Test Invariants
def test_turn_taking_permutation_significant_vs_null():
    from social.conversations import run_turn_taking_permutation_test

    # Synchronous planted pairs (0.8 s gap) inside a 180 s recording -> p < 0.05
    sync_events = []
    for k in range(8):
        t0 = 10.0 + k * 20.0
        sync_events.append({"start_s": t0, "end_s": t0 + 0.6})
        sync_events.append({"start_s": t0 + 1.4, "end_s": t0 + 2.0})
    p_sync = run_turn_taking_permutation_test(sync_events, duration_s=180.0, n_perms=500, seed=42)
    assert p_sync["observed_exchanges"] == 8
    assert p_sync["p_value"] < 0.05 and p_sync["significant_005"] is True

    # Widely spaced independent calls (15 s apart) -> 0 exchanges, non-significant
    sparse = [{"start_s": 5.0 + k * 15.0, "end_s": 5.6 + k * 15.0} for k in range(8)]
    p_null = run_turn_taking_permutation_test(sparse, duration_s=180.0, n_perms=500, seed=42)
    assert p_null["observed_exchanges"] == 0
    assert p_null["p_value"] >= 0.05 and p_null["significant_005"] is False


# --------------------------------------------------------- 4. Syntax, Entropy, PCA & GraphML
def test_syntax_entropy_markov_pca_and_graphml():
    from social.conversations import analyze_conversations, to_graphml
    from social.syntax import analyze_syntax, detect_novelty_and_atlas

    # Constant sequence: H1 == 0, H2 == 0
    const_ev = [{"id": f"e{i}", "start_s": float(i), "end_s": i + 0.5, "voice_id": "Voice_A", "call_type": "tonal_whistle"} for i in range(6)]
    s_const = analyze_syntax(const_ev)
    assert s_const["h1_bits"] == 0.0 and s_const["h2_bits"] == 0.0

    # Uniform 4-symbol sequence: H1 == log2(4) == 2.0; 0 <= H2 <= H1 <= log2(K)
    toks = ["Voice_A", "Voice_B", "Voice_C", "burst_pulse"] * 4
    uni_ev = [{"id": f"e{i}", "start_s": float(i * 2), "end_s": i * 2 + 0.5, "voice_id": t, "call_type": "tonal_whistle"} for i, t in enumerate(toks)]
    s_uni = analyze_syntax(uni_ev)
    assert abs(s_uni["h1_bits"] - 2.0) < 1e-4
    assert 0.0 <= s_uni["h2_bits"] <= s_uni["h1_bits"] <= s_uni["max_entropy_bits"] + 1e-6

    # Markov rows sum to 1.0
    for row in s_uni["markov"]["matrix"]:
        assert abs(sum(row) - 1.0) < 1e-3

    # 2D PCA finite for N = 0, 1, 2, 20
    for n in (0, 1, 2, 20):
        evs = [
            {"id": f"e{i}", "start_s": float(i), "end_s": i + 0.5, "duration_ms": 500.0,
             "f_min_hz": 5000.0 + i * 100, "f_max_hz": 12000.0, "f_peak_hz": 8000.0 + i * 50,
             "voice_id": f"Voice_{i % 3}", "call_type": "tonal_whistle", "contour": [[0.0, 6000.0], [0.5, 10000.0 + i * 50]]}
            for i in range(n)
        ]
        atl = detect_novelty_and_atlas(evs)["atlas"]
        assert len(atl) == n
        for pt in atl:
            assert np.isfinite(pt["x"]) and np.isfinite(pt["y"]) and np.isfinite(pt["novelty_score"])

    # GraphML parses as valid XML
    conv = analyze_conversations(uni_ev, duration_s=40.0, n_perms=100)
    xml_str = to_graphml(conv["graph"])
    root = ET.fromstring(xml_str)
    assert root.tag.endswith("graphml")


# --------------------------------------------------------- 5. Pod Catalog & v2.0 API
def test_pod_catalog_and_v2_api_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    from api.main import app
    from social.catalog import PodCatalog
    from social.sigid import normalize_contour

    cat = PodCatalog(str(tmp_path / "catalog"))
    tmpl = normalize_contour([[0.0, 6000.0], [0.5, 11000.0], [1.0, 14000.0]]).tolist()
    saved = cat.save_voice("Nautilus", tmpl, notes="Atlantic pod lead")
    assert saved["name"] == "Nautilus"
    matched = cat.match_contour(tmpl, min_sim=0.78)
    assert matched is not None and matched["name"] == "Nautilus" and matched["similarity"] >= 0.99
    assert cat.delete_voice(saved["id"]) is True

    c = TestClient(app)
    h = c.get("/api/health").json()
    assert h["version"] == "2.0.0"
    assert h["references_count"] >= 61

    s = c.get("/api/samples/pod_dialogue")
    assert s.status_code == 200
    aid = s.json()["id"]

    pi = c.get(f"/api/audio/{aid}/pod-intelligence")
    assert pi.status_code == 200
    data = pi.json()
    assert data["sigid"]["n_signature_candidates"] >= 3
    assert data["conversations"]["permutation_test"]["p_value"] < 0.05
    assert len(data["atlas"]) == data["n_events"]

    gml = c.get(f"/api/audio/{aid}/social.graphml")
    assert gml.status_code == 200
    assert ET.fromstring(gml.text).tag.endswith("graphml")

    rv2 = c.get(f"/api/audio/{aid}/raven-v2")
    assert rv2.status_code == 200
    assert "Voice_ID\tCall_Type" in rv2.text.splitlines()[0]
