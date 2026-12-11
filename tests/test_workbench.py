"""Workbench tests: DSP helpers, exports, and AppTest navigation.

These cover the frontend redesign (frontend/dsp.py, components/audio_player,
app.py) without touching backend behaviour. AppTest drives the real app:
Analyze must open by default, Benchmarks/Library must navigate cleanly.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "frontend"))

from dsp import (bandpass, display_spectrogram, dynamic_range, segment_events,
                 raven_selection_table, events_to_json, lab_report_html, RAVEN_HEADER)

SR = 22050


def _tone(freq=4000.0, dur=2.0, sr=SR):
    t = np.arange(int(dur * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_bandpass_safety_and_bounds():
    y = _tone()
    out = bandpass(y, SR, 2000, 6000)
    assert out.shape == y.shape and np.isfinite(out).all()
    # in-band tone survives much better than out-of-band energy
    t = np.arange(len(y)) / SR
    ref_in = np.sin(2 * np.pi * 4000 * t)
    assert np.corrcoef(out, ref_in)[0, 1] > 0.9
    # NaN input must not poison output (sosfiltfilt failure mode)
    yn = y.copy(); yn[100] = np.nan
    assert np.isfinite(bandpass(yn, SR, 2000, 6000)).all()
    # full range + degenerate bounds pass through unchanged
    assert np.allclose(bandpass(y, SR, 0, SR // 2), y)
    assert bandpass(y, SR, 9000, 1000).shape == y.shape
    # very short clips don't crash
    assert bandpass(y[:10], SR, 2000, 6000).shape == (10,)


def test_display_spectrogram_modes_and_range():
    y = _tone()
    for mode in ("log-mel", "pcen", "stft"):
        z = display_spectrogram(y, SR, mode=mode)
        assert z.ndim == 2 and np.isfinite(z).all(), mode
    z = display_spectrogram(y, SR, mode="log-mel")
    assert z.shape[0] == 64
    lo, hi = dynamic_range(z, contrast=60.0)
    assert hi - lo == 60.0


def test_segment_events_merges_and_short_clip():
    win = 2.0 * SR
    y = np.concatenate([_tone(dur=5.0)])  # 5 s: above single window

    def always_whistle(w):
        return 0, 0.9, np.array([0.9, 0.03, 0.03, 0.04])

    ev = segment_events(always_whistle, y, SR, window_sec=2.0, hop_sec=0.5, threshold=0.55)
    assert len(ev) >= 1 and ev[0]["begin_s"] == 0.0
    assert ev[0]["end_s"] <= 5.0 and ev[0]["n_windows"] >= 2
    assert ev[0]["peak_conf"] == 0.9

    def never(w):
        return 3, 0.2, np.array([0.2, 0.2, 0.2, 0.4])

    assert segment_events(never, y, SR) == []  # nothing above threshold
    short = segment_events(always_whistle, _tone(dur=1.0), SR)
    assert len(short) == 1 and short[0]["end_s"] == 1.0


def test_raven_table_exact_format():
    events = [{"begin_s": 0.5, "end_s": 2.5, "label": 0, "peak_conf": 0.93},
              {"begin_s": 3.0, "end_s": 4.25, "label": 1, "peak_conf": 0.61}]
    txt = raven_selection_table(events, ["whistle", "click"], (2000, 10000))
    lines = txt.rstrip("\n").split("\n")
    assert lines[0].split("\t") == RAVEN_HEADER
    assert len(lines) == 3
    row = lines[1].split("\t")
    assert row == ["1", "Spectrogram", "1", "0.500", "2.500", "2000", "10000", "whistle", "0.930"]
    assert txt.endswith("\n") and "\t" in txt


def test_json_and_html_exports():
    events = [{"begin_s": 0.0, "end_s": 2.0, "label": 0, "peak_conf": 0.8}]
    import json as _json
    payload = _json.loads(events_to_json(events, {"source": "test"}))
    assert payload["events"][0]["label"] == 0 and payload["recording"]["source"] == "test"

    doc = lab_report_html("Test Recording", {"peak_freq_hz": 4200.0, "rms": 0.1},
                          {"label": "whistle", "confidence": 0.81, "abstained": False},
                          {"representation": "log-mel"}, events, ["whistle"])
    assert "<!DOCTYPE html>" in doc and "whistle" in doc and "4200" in doc
    abst = lab_report_html("T", {}, {"label": "—", "confidence": 0.4, "abstained": True}, {}, [], [])
    assert "ABSTAINED" in abst


def test_audio_player_html_is_self_contained():
    from components.audio_player import audio_player_html
    doc = audio_player_html(_tone(dur=0.5), SR)
    assert "data:audio/wav;base64," in doc
    assert "0.25" in doc and "playbackRate" in doc  # time-expansion pills + rate control
    assert "#09090B" in doc  # matches canvas exactly


def test_apptest_navigation_three_views():
    pytest = __import__("pytest")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)
    at = AppTest.from_file(os.path.join(root, "frontend", "app.py"), default_timeout=180)
    at.run()
    assert len(at.exception) == 0
    nav = None
    for r in at.radio:
        if r.label == "Nav":
            nav = r
    assert nav is not None, [r.label for r in at.radio]
    assert nav.value == "Analyze"  # opens directly into the workbench
    # Re-find the Nav radio each run: AppTest element proxies go stale after
    # a rerun (holding one raises KeyError on the next run's widget state).
    for page in ("Benchmarks", "Library", "Analyze"):
        nav = [r for r in at.radio if r.label == "Nav"][0]
        nav.set_value(page).run()
        assert len(at.exception) == 0, (page, [str(e) for e in at.exception][:1])
