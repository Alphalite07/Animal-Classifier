"""Unified DELPHINUS v2.0.0 Pod Intelligence Pipeline & Multi-Voice Preset Generator."""
from __future__ import annotations

from typing import Any

import numpy as np

from acoustics.repertoire import decompose_recording
from social.catalog import PodCatalog
from social.context import behavioral_context_timeline
from social.conversations import analyze_conversations
from social.linguistics import analyze_linguistics
from social.sigid import discover_signature_whistles
from social.syntax import detect_novelty_and_atlas


def analyze_pod_intelligence(
    y: np.ndarray,
    sr: int,
    *,
    duration_s: float | None = None,
    catalog: PodCatalog | None = None,
    n_perms: int = 1000,
) -> dict[str, Any]:
    """Run full v2.0.0 Pod Intelligence pipeline on a mono audio waveform."""
    dur = float(duration_s) if duration_s is not None else (len(y) / max(1, sr))
    events = decompose_recording(y, sr)
    sigid = discover_signature_whistles(events, catalog=catalog)
    conversations = analyze_conversations(events, dur, n_perms=n_perms)
    linguistics = analyze_linguistics(events)
    novelty_atlas = detect_novelty_and_atlas(events)
    context = behavioral_context_timeline(events, dur)

    repertoire_counts: dict[str, int] = {}
    for ev in events:
        ct = str(ev.get("call_type", "unknown"))
        repertoire_counts[ct] = repertoire_counts.get(ct, 0) + 1

    perm = conversations["permutation_test"]
    n_voices = max(sigid["n_signature_candidates"], len(sigid["voices"]))
    summary = (
        f"{n_voices} Candidate Dolphin Voice{'s' if n_voices != 1 else ''} · "
        f"{conversations['n_exchanges']} Turn-Taking Exchange{'s' if conversations['n_exchanges'] != 1 else ''} "
        f"(p = {perm['p_value']:.4f}) · Primary Context: {context['primary_context']}"
    )

    return {
        "version": "2.0.0",
        "duration_s": round(dur, 3),
        "n_events": len(events),
        "summary": summary,
        "scope_note": "Literature-grounded acoustic correlates — not literal English translation.",
        "repertoire_counts": repertoire_counts,
        "events": events,
        "sigid": sigid,
        "conversations": conversations,
        "syntax": linguistics,
        "linguistics": linguistics,
        "atlas": novelty_atlas["atlas"],
        "novel_calls": novelty_atlas["novel_calls"],
        "atlas_explained_variance": novelty_atlas["explained_variance_ratio"],
        "context": context,
    }


def make_pod_dialogue_wav(sr: int = 48000, seed: int = 2026) -> np.ndarray:
    """Synthesize an 18 s 48 kHz Multi-Voice Pod Dialogue preset showcasing all v2.0 features:
      - 3 distinct stereotyped signature whistles (Voice A upsweep, Voice B arch, Voice C downsweep)
        occurring in repeated SIGID bouts (1–10 s spacing) with synchronous turn-taking replies
      - 1 vocal copy / contour-matched reply (Voice A echoed at +0.65 s)
      - 1 high-arousal burst-pulse packet (ICI ~4 ms, 250 pulses/s)
      - 1 terminal feeding buzz (accelerating ICI 42 ms -> 6 ms)
    """
    dur = 18.0
    n = int(sr * dur)
    rng = np.random.default_rng(seed)
    y = (0.008 * rng.standard_normal(n)).astype(np.float32)

    def add_whistle(t0: float, length: float, shape: str) -> None:
        i0 = int(t0 * sr)
        m = int(length * sr)
        i1 = min(n, i0 + m)
        m = i1 - i0
        if m <= 0:
            return
        u = np.linspace(0.0, 1.0, m, dtype=np.float64)
        env = np.sin(np.pi * u) ** 0.7
        if shape == "A":  # Upsweep 5.5 -> 13.5 kHz
            f = 5500.0 + 8000.0 * u
        elif shape == "B":  # Arch 8.0 -> 15.5 -> 8.5 kHz
            f = 8000.0 + 7500.0 * np.sin(np.pi * u)
        else:  # Downsweep 16.0 -> 6.5 kHz
            f = 16000.0 - 9500.0 * u
        phase = 2.0 * np.pi * np.cumsum(f) / sr
        sig = 0.42 * env * (np.sin(phase) + 0.12 * np.sin(2.0 * phase))
        y[i0:i1] += sig.astype(np.float32)

    def add_burst_pulse(t0: float, length: float = 0.65) -> None:
        # 250 pulses/s (4 ms ICI) broadband packet
        t = t0
        click_n = max(8, int(0.0009 * sr))
        while t < t0 + length:
            c0 = int(t * sr)
            c1 = min(n, c0 + click_n)
            k = c1 - c0
            if k > 0:
                u = np.linspace(-2.0, 2.0, k)
                env = np.exp(-0.5 * u * u)
                y[c0:c1] += (0.62 * env * np.sin(2.0 * np.pi * 12500.0 * np.arange(k) / sr)).astype(np.float32)
            t += 0.004
            
    def add_feeding_buzz(t0: float) -> None:
        # Accelerating click train: ICI drops smoothly from 42 ms down to 6 ms
        t = t0
        click_n = max(8, int(0.0012 * sr))
        icis = np.linspace(0.042, 0.006, 26)
        for ici in icis:
            c0 = int(t * sr)
            c1 = min(n, c0 + click_n)
            k = c1 - c0
            if k > 0:
                u = np.linspace(-2.0, 2.0, k)
                env = np.exp(-0.5 * u * u)
                y[c0:c1] += (0.68 * env * np.sin(2.0 * np.pi * 15500.0 * np.arange(k) / sr)).astype(np.float32)
            t += float(ici)

    # Dialogue bout 1: Voice A -> Voice A copy -> Voice B reply -> Voice C reply
    add_whistle(0.4, 0.65, "A")
    add_whistle(1.65, 0.65, "A")   # vocal copy reply (+0.60 s)
    add_whistle(2.90, 0.70, "B")   # Voice B reply (+0.60 s)
    add_whistle(4.20, 0.65, "C")   # Voice C reply (+0.60 s)

    # Dialogue bout 2: SIGID repeats (2–4 s spacing) + burst pulse squawk
    add_whistle(5.80, 0.65, "A")
    add_whistle(7.10, 0.70, "B")
    add_burst_pulse(8.45, 0.65)
    add_whistle(9.75, 0.65, "C")

    # Dialogue bout 3: SIGID completion + terminal feeding buzz
    add_whistle(11.30, 0.65, "A")
    add_whistle(12.60, 0.70, "B")
    add_whistle(13.90, 0.65, "C")
    add_feeding_buzz(15.20)

    return np.clip(y, -0.98, 0.98).astype(np.float32)
