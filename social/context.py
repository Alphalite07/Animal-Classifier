"""Behavioral Context Timeline (DELPHINUS v2.0.0).

Scores sliding windows across 5 transparent, literature-grounded acoustic
behavioral states (Foraging, Social Cohesion, High-Arousal / Agonistic,
Traveling / Scanning, Quiet) with full feature breakdown and explicit caveat:
"Literature-grounded acoustic correlate — not literal translation."
"""
from __future__ import annotations

from typing import Any

STATES = (
    "Foraging",
    "Social Cohesion",
    "High-Arousal / Agonistic",
    "Traveling / Scanning",
    "Quiet",
)


def behavioral_context_timeline(
    events: list[dict[str, Any]],
    duration_s: float,
    *,
    window_s: float = 30.0,
) -> dict[str, Any]:
    """Segment recording into behavioral context windows with transparent feature counts."""
    dur = max(float(duration_s), max((float(e["end_s"]) for e in events), default=0.0), 1.0)
    win = window_s if dur >= window_s * 1.5 else max(4.0, round(dur / 4.0, 1))

    segments: list[dict[str, Any]] = []
    state_totals: dict[str, float] = {s: 0.0 for s in STATES}

    t = 0.0
    while t < dur - 1e-6:
        t_end = min(dur, t + win)
        in_win = [e for e in events if float(e["start_s"]) < t_end and float(e["end_s"]) > t]

        counts = {
            "tonal_whistle": 0,
            "burst_pulse": 0,
            "feeding_buzz": 0,
            "click_train": 0,
            "overlapping_chorus": 0,
        }
        copies = 0
        replies = 0
        for e in in_win:
            ct = str(e.get("call_type", ""))
            if ct in counts:
                counts[ct] += 1
            if e.get("is_vocal_copy"):
                copies += 1
            if e.get("reply_latency_s") is not None:
                replies += 1

        # Transparent literature-grounded scoring
        if not in_win:
            state = "Quiet"
            rationale = "No structured cetacean vocalizations detected in this window."
        elif counts["feeding_buzz"] >= 1:
            state = "Foraging"
            rationale = f"{counts['feeding_buzz']} terminal feeding buzz(es) detected (Au 1993)."
        elif counts["burst_pulse"] >= 1 and counts["burst_pulse"] >= counts["tonal_whistle"]:
            state = "High-Arousal / Agonistic"
            rationale = f"{counts['burst_pulse']} burst-pulse packet(s) detected (Herzing 1996)."
        elif counts["tonal_whistle"] + counts["overlapping_chorus"] >= 1 and (
            replies >= 1 or copies >= 1 or counts["overlapping_chorus"] >= 1 or counts["tonal_whistle"] >= counts["click_train"]
        ):
            state = "Social Cohesion"
            rationale = (
                f"{counts['tonal_whistle']} whistle(s), {counts['overlapping_chorus']} chorus(es), "
                f"{replies} turn-taking reply(ies), {copies} vocal copy(ies) (Janik & Sayigh 2013; King & Janik 2013)."
            )
        elif counts["click_train"] >= 1:
            state = "Traveling / Scanning"
            rationale = f"{counts['click_train']} steady echolocation click train(s) (Au 1993)."
        else:
            state = "Social Cohesion"
            rationale = "Mixed tonal/pulsed vocal activity."

        span = round(t_end - t, 3)
        state_totals[state] += span
        segments.append({
            "start_s": round(t, 2),
            "end_s": round(t_end, 2),
            "state": state,
            "n_events": len(in_win),
            "counts": counts,
            "replies": replies,
            "vocal_copies": copies,
            "rationale": rationale,
        })
        t = t_end

    non_quiet = {s: v for s, v in state_totals.items() if s != "Quiet" and v > 0}
    if non_quiet:
        ordered_states = sorted(non_quiet.items(), key=lambda kv: -kv[1])
        primary = " & ".join(s for s, _v in ordered_states[:2])
    else:
        primary = "Quiet"

    return {
        "window_s": win,
        "primary_context": primary,
        "segments": segments,
        "state_durations_s": {k: round(v, 2) for k, v in state_totals.items()},
        "scope_note": "Literature-grounded acoustic correlate — not literal translation.",
    }
