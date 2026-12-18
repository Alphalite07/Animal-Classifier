"""5-Class Acoustic Repertoire Decomposition (DELPHINUS v2.0.0).

Deterministically decomposes hydrophone audio windows into 5 physics-grounded
cetacean vocalization classes (plus ambient/quiet skip):
  1. tonal_whistle      — narrowband harmonic FM contour (2–25 kHz, >=100 ms)
  2. burst_pulse        — rapid broadband pulse packets (200–1,200 pulses/s, ICI < 10 ms; Herzing 1996)
  3. feeding_buzz       — accelerating echolocation click train (negative ICI slope toward < 15 ms; Au 1993)
  4. click_train        — impulsive broadband clicks at steady moderate ICI (15–250 ms; Au 1993)
  5. overlapping_chorus — >= 2 concurrent tonal whistle ridges or dense simultaneous vocalizations

Every event includes exact measurable acoustic physics telemetry and a
literature-grounded behavioral correlate with an explicit scope note
("Literature-grounded acoustic correlate — not literal translation").
"""
from __future__ import annotations

from typing import Any

import numpy as np

from feature_extraction.features import stft_mag
from preprocessing.audio_health import remove_dc
from preprocessing.contours import extract_whistle_contour

REPERTOIRE_CLASSES = (
    "tonal_whistle",
    "burst_pulse",
    "feeding_buzz",
    "click_train",
    "overlapping_chorus",
)

LITERATURE_CONTEXT: dict[str, dict[str, str]] = {
    "tonal_whistle": {
        "plain_name": "Tonal Whistle",
        "context": "Narrowband FM whistle contour — associated with social cohesion, contact maintenance, and individual identity.",
        "citation": "Janik & Sayigh (2013), J. Comp. Physiol. A",
        "scope_note": "Literature-grounded acoustic correlate — not literal translation.",
    },
    "burst_pulse": {
        "plain_name": "Burst-Pulse Packet",
        "context": "Rapid broadband pulse train (ICI < 10 ms, 200–1,200 pulses/s) — associated with high-arousal, agonistic, or competitive social interactions.",
        "citation": "Herzing (1996), Aquatic Mammals",
        "scope_note": "Literature-grounded acoustic correlate — not literal translation.",
    },
    "feeding_buzz": {
        "plain_name": "Terminal Feeding Buzz",
        "context": "Accelerating echolocation click train with rapidly decreasing ICI (< 15 ms) — associated with terminal prey capture and close-range foraging.",
        "citation": "Au (1993), The Sonar of Dolphins",
        "scope_note": "Literature-grounded acoustic correlate — not literal translation.",
    },
    "click_train": {
        "plain_name": "Echolocation Click Train",
        "context": "Impulsive broadband clicks at steady moderate ICI (15–250 ms) — associated with navigation and environmental scanning.",
        "citation": "Au (1993), The Sonar of Dolphins",
        "scope_note": "Literature-grounded acoustic correlate — not literal translation.",
    },
    "overlapping_chorus": {
        "plain_name": "Overlapping Chorus",
        "context": "Multiple concurrent tonal whistle ridges — associated with elevated group arousal, pod reunion, or coordinated social activity.",
        "citation": "King & Janik (2013), PNAS; Herzing (1996)",
        "scope_note": "Literature-grounded acoustic correlate — not literal translation.",
    },
}


def _detect_impulses(y: np.ndarray, sr: int) -> tuple[np.ndarray, float | None, float, float]:
    """Detect impulsive click/pulse peaks and compute ICI median (ms), ICI slope, and pulse rate (Hz)."""
    if len(y) < 32 or sr <= 0:
        return np.zeros(0, dtype=np.float64), None, 0.0, 0.0

    # Envelope via short rectified moving max (0.5 ms)
    abs_y = np.abs(y.astype(np.float64))
    rms = float(np.sqrt(np.mean(abs_y ** 2) + 1e-12))
    peak = float(np.max(abs_y))
    crest = peak / (rms + 1e-12)
    if crest < 3.2 or peak < 0.03:
        return np.zeros(0, dtype=np.float64), None, 0.0, 0.0

    # Adaptive peak threshold: above noise floor and proportional to peak
    med = float(np.median(abs_y))
    thresh = max(med * 6.5, rms * 2.5, peak * 0.22)
    min_sep = max(1, int(round(0.0008 * sr)))  # 0.8 ms refractory (up to 1250 pulses/s)

    peaks: list[int] = []
    i = 1
    n = len(abs_y) - 1
    while i < n:
        if abs_y[i] >= thresh and abs_y[i] >= abs_y[i - 1] and abs_y[i] >= abs_y[i + 1]:
            # Take local maximum inside min_sep window
            end = min(n, i + min_sep)
            j = i + int(np.argmax(abs_y[i:end]))
            peaks.append(j)
            i = j + min_sep
        else:
            i += 1

    if len(peaks) < 3:
        return np.array(peaks, dtype=np.float64) / sr, None, 0.0, 0.0

    times_s = np.array(peaks, dtype=np.float64) / sr
    icis_ms = np.diff(times_s) * 1000.0
    # Filter implausible huge silent gaps (> 500 ms) from ICI statistics
    valid_icis = icis_ms[icis_ms <= 500.0]
    if len(valid_icis) < 2:
        return times_s, None, 0.0, 0.0

    ici_median_ms = float(np.median(valid_icis))
    span_s = max(float(times_s[-1] - times_s[0]), 1e-3)
    pulse_rate_hz = float(len(times_s) / span_s)

    # Linear slope of ICI (ms per click index): negative = accelerating train (feeding buzz)
    x = np.arange(len(valid_icis), dtype=np.float64)
    x_c = x - x.mean()
    denom = float(np.sum(x_c ** 2))
    ici_slope = float(np.sum(x_c * (valid_icis - valid_icis.mean())) / denom) if denom > 0 else 0.0
    return times_s, ici_median_ms, ici_slope, pulse_rate_hz


def _count_concurrent_tonal_ridges(
    mag: np.ndarray,
    freqs: np.ndarray,
    fmin_hz: float = 2000.0,
    fmax_hz: float = 25000.0,
) -> tuple[int, float]:
    """Estimate max concurrent non-harmonic tonal ridges per frame and mean ridge prominence."""
    band = (freqs >= fmin_hz) & (freqs <= min(fmax_hz, float(freqs[-1]) if len(freqs) else fmax_hz))
    idx = np.where(band)[0]
    if len(idx) < 5 or mag.shape[1] == 0:
        return 0, 0.0

    sub = mag[idx, :]
    sub_f = freqs[idx]
    frame_med = np.median(sub, axis=0) + 1e-12
    frame_max = np.max(sub, axis=0) + 1e-12
    prom_ratios = frame_max / frame_med
    mean_prom = float(np.percentile(prom_ratios, 75))

    min_bin_sep = max(3, int(round(600.0 / max(1.0, float(sub_f[1] - sub_f[0])))))
    multi_frames = 0
    max_voices = 0

    for t in range(sub.shape[1]):
        col = sub[:, t]
        thr = max(float(frame_med[t]) * 5.0, float(frame_max[t]) * 0.30)
        if float(frame_max[t]) < float(frame_med[t]) * 4.5:
            continue
        # Local spectral peaks
        cand: list[tuple[float, float]] = []
        for k in range(1, len(col) - 1):
            if col[k] >= thr and col[k] >= col[k - 1] and col[k] >= col[k + 1]:
                cand.append((float(col[k]), float(sub_f[k])))
        cand.sort(reverse=True)
        chosen_f: list[float] = []
        for _val, f_hz in cand:
            # Exclude nearby bins and integer harmonics (2x, 3x) of stronger ridges
            too_close = any(abs(f_hz - cf) < max(700.0, min_bin_sep * float(sub_f[1] - sub_f[0])) for cf in chosen_f)
            is_harmonic = any(
                abs(f_hz - 2.0 * cf) < 0.08 * (2.0 * cf) or abs(f_hz - 3.0 * cf) < 0.08 * (3.0 * cf)
                for cf in chosen_f
            )
            if not too_close and not is_harmonic:
                chosen_f.append(f_hz)
                if len(chosen_f) >= 4:
                    break
        if len(chosen_f) >= 2:
            multi_frames += 1
        if len(chosen_f) > max_voices:
            max_voices = len(chosen_f)

    # Require >= 20% of frames (at least 3 frames) to exhibit >= 2 concurrent independent ridges
    overlap_count = max_voices if multi_frames >= max(3, int(0.20 * sub.shape[1])) else (1 if mean_prom > 4.5 else 0)
    return int(overlap_count), mean_prom


def classify_call_window(
    y: np.ndarray,
    sr: int,
    *,
    start_s: float = 0.0,
) -> dict[str, Any]:
    """Classify one audio window into one of the 5 repertoire classes (or quiet/ambient)."""
    y_clean = remove_dc(np.asarray(y, dtype=np.float32).reshape(-1))
    dur_ms = round((len(y_clean) / max(1, sr)) * 1000.0, 1)
    if len(y_clean) < 128 or sr <= 0:
        return {
            "call_type": "ambient_noise",
            "confidence": 0.9,
            "start_s": round(start_s, 3),
            "end_s": round(start_s + dur_ms / 1000.0, 3),
            "duration_ms": dur_ms,
            "f_min_hz": 0.0,
            "f_max_hz": 0.0,
            "f_peak_hz": 0.0,
            "ici_median_ms": None,
            "ici_slope": 0.0,
            "pulse_rate_hz": 0.0,
            "overlap_count": 0,
            "contour": [],
            "plain_name": "Ambient Ocean Noise",
            "context": "No structured cetacean vocalization detected above ambient floor.",
            "citation": "Erbe & Wei (2025)",
            "scope_note": "Literature-grounded acoustic correlate — not literal translation.",
        }

    rms = float(np.sqrt(np.mean(y_clean ** 2) + 1e-12))
    peak_raw = float(np.max(np.abs(y_clean)))
    if peak_raw > 1e-6 and peak_raw < 0.2:
        # Gain-normalize quiet unamplified hydrophone windows (e.g. -65 dBFS) without altering SNR
        y_clean = (y_clean / peak_raw * 0.5).astype(np.float32)
        rms = float(np.sqrt(np.mean(y_clean ** 2) + 1e-12))
    crest = float(np.max(np.abs(y_clean))) / (rms + 1e-12)
    n_fft = min(1024, max(256, 1 << int(np.floor(np.log2(len(y_clean))))))
    hop = max(64, n_fft // 4)
    mag = stft_mag(y_clean, n_fft=n_fft, hop=hop)
    freqs = np.linspace(0.0, sr / 2.0, mag.shape[0])
    power = (mag ** 2) + 1e-12
    mean_pow = power.mean(axis=1)
    f_peak_hz = float(freqs[int(np.argmax(mean_pow))]) if len(freqs) else 0.0

    # High-band energy ratio (> 2 kHz)
    hi_mask = freqs >= 2000.0
    hi_ratio = float(mean_pow[hi_mask].sum() / (mean_pow.sum() + 1e-12)) if hi_mask.any() else 0.0

    # 1. Impulse / click / burst-pulse physics
    peak_times, ici_med_ms, ici_slope, pulse_rate_hz = _detect_impulses(y_clean, sr)
    n_impulses = len(peak_times)

    # 2. Tonal contour & concurrent voice overlap physics
    contour_rep = extract_whistle_contour(y_clean, sr, fmin_hz=2000.0, fmax_hz=min(25000.0, sr / 2.0))
    contour_pts = contour_rep["points"]
    contour_dur_ms = float(contour_rep["duration_s"]) * 1000.0
    overlap_count, tonal_prom = _count_concurrent_tonal_ridges(mag, freqs)

    # Compute broadband spectral flatness (> 2 kHz)
    hi_pow = mean_pow[hi_mask] if hi_mask.any() else mean_pow
    flatness = float(np.exp(np.mean(np.log(hi_pow + 1e-12))) / (np.mean(hi_pow) + 1e-12))

    # Decision physics (strictly ordered by measurable acoustic signature)
    call_type = "ambient_noise"
    conf = 0.70

    if peak_raw < 1e-4 or rms < 1e-4 or (hi_ratio < 0.12 and n_impulses < 3 and tonal_prom < 4.5):
        call_type = "ambient_noise"
        conf = 0.88
    elif n_impulses >= 6 and ici_med_ms is not None and ici_med_ms < 10.0 and pulse_rate_hz >= 100.0:
        # Rapid broadband pulse packet (Herzing 1996)
        call_type = "burst_pulse"
        conf = min(0.96, 0.72 + min(0.24, pulse_rate_hz / 1500.0))
    elif n_impulses >= 5 and ici_med_ms is not None and (
        (ici_slope < -1.2 and float(np.min(np.diff(peak_times) * 1000.0)) < 20.0)
        or (ici_slope < -0.5 and ici_med_ms < 25.0)
    ):
        # Accelerating click train dropping toward < 15 ms ICI (Au 1993)
        call_type = "feeding_buzz"
        conf = min(0.95, 0.74 + min(0.21, abs(ici_slope) / 10.0))
    elif n_impulses >= 4 and ici_med_ms is not None and 10.0 <= ici_med_ms <= 300.0 and crest >= 5.5:
        # Steady impulsive echolocation click train (high crest factor distinguishes from continuous whistles)
        call_type = "click_train"
        conf = min(0.94, 0.72 + min(0.22, n_impulses / 40.0))
    elif overlap_count >= 2 and contour_dur_ms >= 100.0 and tonal_prom >= 5.0 and flatness < 0.35:
        # >= 2 concurrent non-harmonic whistle ridges
        call_type = "overlapping_chorus"
        conf = min(0.93, 0.70 + 0.08 * min(3, overlap_count))
    elif contour_dur_ms >= 100.0 and tonal_prom >= 5.0 and flatness < 0.35 and hi_ratio >= 0.20:
        # Narrowband FM tonal whistle
        call_type = "tonal_whistle"
        conf = min(0.96, 0.68 + min(0.28, tonal_prom / 40.0))
    elif n_impulses >= 4 and ici_med_ms is not None and 10.0 <= ici_med_ms <= 300.0:
        call_type = "click_train"
        conf = min(0.94, 0.72 + min(0.22, n_impulses / 40.0))
    elif tonal_prom >= 4.0 and hi_ratio >= 0.25 and contour_dur_ms >= 80.0:
        call_type = "tonal_whistle"
        conf = 0.65

    meta = LITERATURE_CONTEXT.get(
        call_type,
        {
            "plain_name": "Ambient Ocean Noise",
            "context": "Background ambient ocean sound without structured cetacean vocalizations.",
            "citation": "Erbe & Wei (2025)",
            "scope_note": "Literature-grounded acoustic correlate — not literal translation.",
        },
    )

    f_min = float(contour_rep["f_min_hz"]) if contour_rep["f_min_hz"] is not None else round(f_peak_hz * 0.7, 1)
    f_max = float(contour_rep["f_max_hz"]) if contour_rep["f_max_hz"] is not None else round(min(sr / 2.0, f_peak_hz * 1.3), 1)
    shifted_contour = [[round(float(t) + start_s, 3), round(float(f), 1)] for t, f in contour_pts]

    return {
        "call_type": call_type,
        "confidence": round(float(conf), 3),
        "start_s": round(float(start_s), 3),
        "end_s": round(float(start_s + len(y_clean) / sr), 3),
        "duration_ms": dur_ms,
        "f_min_hz": round(f_min, 1),
        "f_max_hz": round(f_max, 1),
        "f_peak_hz": round(f_peak_hz, 1),
        "ici_median_ms": round(ici_med_ms, 2) if ici_med_ms is not None else None,
        "ici_slope": round(ici_slope, 3),
        "pulse_rate_hz": round(pulse_rate_hz, 1),
        "overlap_count": int(overlap_count),
        "contour": shifted_contour,
        **meta,
    }


def decompose_recording(
    y: np.ndarray,
    sr: int,
    *,
    win_s: float = 0.9,
    hop_s: float = 0.45,
    min_conf: float = 0.58,
) -> list[dict[str, Any]]:
    """Segment a recording into non-overlapping discrete vocalization events using energy-gated windows."""
    y_clean = remove_dc(np.asarray(y, dtype=np.float32).reshape(-1))
    if len(y_clean) == 0 or sr <= 0:
        return []
    peak_all = float(np.max(np.abs(y_clean)))
    if peak_all > 1e-5 and peak_all < 0.25:
        y_clean = (y_clean / peak_all * 0.8).astype(np.float32)

    dur_s = len(y_clean) / sr
    if dur_s <= win_s * 1.25:
        ev = classify_call_window(y_clean, sr, start_s=0.0)
        if ev["call_type"] != "ambient_noise" and ev["confidence"] >= min_conf:
            ev["id"] = "ev_000"
            return [ev]
        return []

    # Energy-based active regions (50 ms frames) so discrete calls keep exact onset/offset timestamps
    frame_n = max(1, int(round(0.05 * sr)))
    n_frames = len(y_clean) // frame_n
    if n_frames < 4:
        return []
    frames = y_clean[: n_frames * frame_n].reshape(n_frames, frame_n)
    f_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    noise_floor = float(np.percentile(f_rms, 20))
    peak_rms = float(np.percentile(f_rms, 98))
    active_thr = max(noise_floor * 2.4, peak_rms * 0.14, 0.012)
    active = f_rms >= active_thr

    # Morphological closing: bridge brief gaps <= 150 ms (3 frames)
    closed = active.copy()
    gap = 3
    for i in range(n_frames):
        if not closed[i]:
            lo = max(0, i - gap)
            hi = min(n_frames, i + gap + 1)
            if active[lo:i].any() and active[i + 1 : hi].any():
                closed[i] = True

    spans: list[tuple[float, float]] = []
    in_seg = False
    seg_start = 0
    for i, flag in enumerate(closed):
        if flag and not in_seg:
            seg_start = i
            in_seg = True
        elif not flag and in_seg:
            if (i - seg_start) * 0.05 >= 0.12:
                spans.append((seg_start * 0.05, i * 0.05))
            in_seg = False
    if in_seg and (n_frames - seg_start) * 0.05 >= 0.12:
        spans.append((seg_start * 0.05, n_frames * 0.05))

    # Split very long continuous spans (> 3.0 s) into sliding chunks so long bouts decompose cleanly
    refined_spans: list[tuple[float, float]] = []
    for s0, s1 in spans:
        if s1 - s0 <= 3.0:
            refined_spans.append((s0, s1))
        else:
            cur = s0
            while cur < s1 - 0.15:
                refined_spans.append((cur, min(s1, cur + win_s)))
                cur += hop_s

    events: list[dict[str, Any]] = []
    for s0, s1 in refined_spans:
        i0 = max(0, int(round(s0 * sr)))
        i1 = min(len(y_clean), int(round(s1 * sr)))
        ev = classify_call_window(y_clean[i0:i1], sr, start_s=s0)
        if ev["call_type"] != "ambient_noise" and ev["confidence"] >= min_conf:
            ev["id"] = f"ev_{len(events):03d}"
            events.append(ev)

    return events
