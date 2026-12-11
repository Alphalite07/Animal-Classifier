"""Frontend DSP + export helpers for the Analyze workbench.

Pure functions (no Streamlit) so every behaviour is unit-testable:
- bandpass filtering (zero-phase sosfiltfilt, NaN-safe, bounds-clamped)
- display spectrograms (log-mel / PCEN / linear STFT in dB)
- sliding-window event segmentation over long recordings
- Raven Pro selection-table export (tab-delimited, exact Cornell headers)
- JSON + standalone HTML lab-report exports

Nothing here touches backend modules' contracts: classification still runs
on the 22050 Hz analysis pipeline in feature_extraction/models.
"""
from __future__ import annotations
import html as _html
import io
import json
import numpy as np

RAVEN_HEADER = ["Selection", "View", "Channel", "Begin Time (s)", "End Time (s)",
                "Low Freq (Hz)", "High Freq (Hz)", "Label", "Confidence"]


# ------------------------------------------------------------------ DSP
def bandpass(y: np.ndarray, sr: int, lo_hz: float, hi_hz: float,
             order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass via sosfiltfilt.

    Bounds are clamped into (0, Nyquist) with a guard margin; a degenerate
    or full-range request returns the signal unchanged. NaNs in the input
    are replaced with silence rather than propagated (sosfiltfilt poisons
    the whole trace on a single NaN)."""
    from scipy.signal import butter, sosfiltfilt
    y = np.asarray(y, dtype=np.float64)
    y = np.where(np.isfinite(y), y, 0.0)
    nyq = sr / 2.0
    lo = float(np.clip(lo_hz, 1.0, nyq - 1.0))
    hi = float(np.clip(hi_hz, lo + 1.0, nyq - 0.5)) if hi_hz < nyq else nyq - 0.5
    if hi <= lo or lo <= 1.0 and hi >= nyq - 1.0:
        return y.astype(np.float32)
    sos = butter(order, [lo, hi], btype="band", fs=sr, output="sos")
    # sosfiltfilt needs length > padlen ~= 3*(2*len(sos)+1); short clips pass through
    min_len = 3 * (2 * len(sos) + 1) + 1
    if len(y) <= min_len:
        return y.astype(np.float32)
    return sosfiltfilt(sos, y).astype(np.float32)


def display_spectrogram(y: np.ndarray, sr: int, mode: str = "log-mel",
                        n_fft: int = 1024, hop: int = 512) -> np.ndarray:
    """(freq × time) matrix in dB-like units for the hero spectrogram.

    mode: 'log-mel' | 'pcen' | 'stft'. STFT uses 20*log10 magnitude so the
    dynamic-range slider reads naturally in dB."""
    from feature_extraction.features import log_mel, mel_power, pcen, stft_mag
    y = np.asarray(y, dtype=np.float32)
    if mode == "log-mel":
        return log_mel(y, sr, n_fft=n_fft, hop=hop, mode="log")
    if mode == "pcen":
        return pcen(mel_power(y, sr, n_fft=n_fft, hop=hop))
    mag = stft_mag(y, n_fft=n_fft, hop=hop)
    return (20.0 * np.log10(mag + 1e-8)).astype(np.float32)


def dynamic_range(z: np.ndarray, lo_pct: float = 5.0, hi_pct: float = 99.0,
                  contrast: float = 60.0) -> tuple[float, float]:
    """(zmin, zmax) for display: centre on the percentile band, wide by the
    requested dynamic range in dB."""
    hi = float(np.nanpercentile(z, hi_pct))
    return (hi - contrast, hi)


# --------------------------------------------------------- segmentation
def segment_events(prob_fn, y: np.ndarray, sr: int, window_sec: float = 2.0,
                   hop_sec: float = 0.5, threshold: float = 0.55,
                   min_gap_sec: float = 0.5) -> list[dict]:
    """Sliding-window event pass over a long recording.

    prob_fn(window) -> (label_index, confidence, probs) is called per hop.
    Windows at/above threshold are merged (gap <= min_gap_sec) into events:
    {begin_s, end_s, label, peak_conf, mean_conf, n_windows}.

    Short recordings (< 1 window) produce a single whole-clip event so the
    timeline is never empty for a classified clip."""
    y = np.asarray(y, dtype=np.float32)
    win = int(round(window_sec * sr))
    hop = max(1, int(round(hop_sec * sr)))
    if len(y) <= win:
        idx, conf, _ = prob_fn(y)
        if conf >= threshold:
            return [{"begin_s": 0.0, "end_s": round(len(y) / sr, 3),
                     "label": int(idx), "peak_conf": float(conf),
                     "mean_conf": float(conf), "n_windows": 1}]
        return []
    hits: list[dict] = []
    starts = list(range(0, len(y) - win + 1, hop))
    if starts and starts[-1] + win < len(y):  # trailing partial window
        starts.append(len(y) - win)
    for s in starts:
        w = y[s:s + win]
        idx, conf, _ = prob_fn(w)
        if conf >= threshold:
            hits.append({"begin_s": s / sr, "end_s": (s + win) / sr,
                         "label": int(idx), "conf": float(conf)})
    events: list[dict] = []
    for h in hits:
        if events and h["label"] == events[-1]["label"] and h["begin_s"] - events[-1]["end_s"] <= min_gap_sec:
            e = events[-1]
            e["end_s"] = h["end_s"]
            e["peak_conf"] = max(e["peak_conf"], h["conf"])
            e["_confs"].append(h["conf"]); e["n_windows"] += 1
        else:
            events.append({"begin_s": h["begin_s"], "end_s": h["end_s"],
                           "label": h["label"], "peak_conf": h["conf"],
                           "_confs": [h["conf"]], "n_windows": 1})
    for e in events:
        e["mean_conf"] = float(np.mean(e.pop("_confs")))
        e["begin_s"] = round(e["begin_s"], 3); e["end_s"] = round(e["end_s"], 3)
    return events


# ---------------------------------------------------------------- exports
def _fmt(v, nd: int = 3) -> str:
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def raven_selection_table(events: list[dict], class_names: list[str],
                          freq_bounds_hz: tuple[float, float] = (0.0, 11025.0),
                          channel: int = 1) -> str:
    """Tab-delimited Raven Pro 1.5+ selection table.

    Header order is fixed by Cornell: Selection, View, Channel, Begin Time,
    End Time, Low Freq, High Freq, Label, Confidence."""
    lines = ["\t".join(RAVEN_HEADER)]
    for i, e in enumerate(events, 1):
        lab = e.get("label_name") or (class_names[int(e["label"])] if class_names else str(e["label"]))
        row = [str(i), "Spectrogram", str(channel),
               _fmt(e["begin_s"]), _fmt(e["end_s"]),
               f"{freq_bounds_hz[0]:.0f}", f"{freq_bounds_hz[1]:.0f}",
               str(lab), _fmt(e.get("peak_conf", e.get("confidence", 0.0)))]
        lines.append("\t".join(row))
    return "\n".join(lines) + "\n"


def events_to_json(events: list[dict], meta: dict | None = None) -> str:
    payload = {"events": events}
    if meta:
        payload["recording"] = meta
    return json.dumps(payload, indent=2, default=float)


def lab_report_html(title: str, stats: dict, prediction: dict, dsp: dict,
                    events: list[dict], class_names: list[str]) -> str:
    """Standalone printable HTML — no external assets, inline CSS only."""
    def row(k, v):
        return f"<tr><td>{_html.escape(str(k))}</td><td>{_html.escape(_fmt(v) if isinstance(v, (int, float)) else str(v))}</td></tr>"
    stat_rows = "".join(row(k, v) for k, v in stats.items())
    dsp_rows = "".join(row(k, v) for k, v in dsp.items())
    ev_rows = ""
    for e in events:
        lab = e.get("label_name") or (class_names[int(e["label"])] if class_names and "label" in e else "—")
        ev_rows += (f"<tr><td>{_fmt(e['begin_s'])}</td><td>{_fmt(e['end_s'])}</td>"
                    f"<td>{_html.escape(str(lab))}</td><td>{_fmt(e.get('peak_conf', 0.0))}</td></tr>\n")
    if not ev_rows:
        ev_rows = '<tr><td colspan="4">No events above threshold.</td></tr>'
    pred_label = prediction.get("label", "—")
    conf = prediction.get("confidence", 0.0)
    abst = prediction.get("abstained", False)
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{_html.escape(title)}</title>
<style>
body{{font-family:Inter,Helvetica,Arial,sans-serif;background:#fff;color:#111;max-width:820px;margin:40px auto;padding:0 24px;}}
h1{{font-size:18px;letter-spacing:0.06em;text-transform:uppercase;font-weight:600;}}
h2{{font-size:11px;letter-spacing:0.14em;text-transform:uppercase;color:#555;margin-top:28px;}}
table{{border-collapse:collapse;width:100%;font-size:13px;}}
td,th{{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left;font-variant-numeric:tabular-nums;}}
td:last-child,th:last-child{{text-align:right;}}
.abstain{{color:#B45309;font-weight:600;}}
.note{{color:#666;font-size:11px;margin-top:24px;}}
</style></head><body>
<h1>{_html.escape(title)}</h1>
<p>Predicted: <strong>{_html.escape(str(pred_label))}</strong> ({_fmt(conf)} confidence)
{'<span class="abstain">ABSTAINED — below calibrated threshold</span>' if abst else ''}</p>
<h2>Spectral statistics</h2><table>{stat_rows}</table>
<h2>DSP settings</h2><table>{dsp_rows}</table>
<h2>Detected events</h2>
<table><tr><th>Begin (s)</th><th>End (s)</th><th>Label</th><th>Confidence</th></tr>{ev_rows}</table>
<p class="note">Generated by Dolphin Acoustic Intelligence (DELPHINUS workbench).
Simulation presets are labelled as such; OpenWhistle metrics are real-data benchmark results.</p>
</body></html>"""
