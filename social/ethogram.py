"""Ethogram Semantic Grounding Engine (DELPHINUS v2.0.0).

Aligns timestamped behavioral ethogram CSV logs (`timestamp_s,behavior` or
`start_s,end_s,behavior`) against detected cetacean vocal motifs / voices /
call types and computes:
  - Semantic Lift = P(motif | behavior) / P(motif)
  - Mutual Information I(Motif; Behavior) in bits (>= 0)
  - Exact Phipson–Smyth permutation p-value = (count(null >= obs) + 1) / (N_perm + 1)
  - Benjamini–Hochberg FDR-adjusted q-values (q >= p, q <= 1.0)
"""
from __future__ import annotations

import csv
import io
from collections import Counter
from typing import Any, Sequence

import numpy as np

DEMO_ETHOGRAM_CSV = """start_s,end_s,behavior
0.0,5.2,reunion_approach
5.2,7.9,social_milling
7.9,9.3,agonistic_chase
9.3,14.8,reunion_approach
14.8,18.0,foraging_pursuit
"""


def parse_ethogram_csv(csv_text: str, *, default_window_s: float = 2.0) -> list[dict[str, Any]]:
    """Parse timestamped CSV (`start_s,end_s,behavior` or `timestamp_s,behavior`)."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    rows: list[dict[str, Any]] = []
    for r in reader:
        if not r:
            continue
        norm = {str(k).strip().lower(): str(v).strip() for k, v in r.items() if k is not None}
        beh = norm.get("behavior") or norm.get("behaviour") or norm.get("state") or norm.get("context") or ""
        if not beh:
            continue
        if "start_s" in norm and "end_s" in norm and norm["start_s"] and norm["end_s"]:
            s0, s1 = float(norm["start_s"]), float(norm["end_s"])
        elif "timestamp_s" in norm and norm["timestamp_s"]:
            ts = float(norm["timestamp_s"])
            s0, s1 = max(0.0, ts - default_window_s / 2.0), ts + default_window_s / 2.0
        elif "time_s" in norm and norm["time_s"]:
            ts = float(norm["time_s"])
            s0, s1 = max(0.0, ts - default_window_s / 2.0), ts + default_window_s / 2.0
        else:
            continue
        if s1 > s0:
            rows.append({"start_s": s0, "end_s": s1, "behavior": beh})
    return rows


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    """Exact Benjamini–Hochberg (1995) step-up FDR q-values (guaranteed p <= q <= 1.0)."""
    m = len(p_values)
    if m == 0:
        return []
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    q_sorted = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        val = (p[order[rank_idx]] * m) / rank
        running_min = min(running_min, val)
        q_sorted[rank_idx] = min(1.0, max(p[order[rank_idx]], running_min))
    q = np.empty(m, dtype=np.float64)
    q[order] = q_sorted
    return [round(float(v), 4) for v in q]


def _mi_bits(motifs: Sequence[str], behaviors: Sequence[str]) -> float:
    n = len(motifs)
    if n == 0:
        return 0.0
    cm = Counter(motifs)
    cb = Counter(behaviors)
    cmb = Counter(zip(motifs, behaviors))
    mi = 0.0
    for (m, b), c in cmb.items():
        p_mb = c / n
        ratio = p_mb / max((cm[m] / n) * (cb[b] / n), 1e-15)
        if ratio > 0:
            mi += p_mb * float(np.log2(ratio))
    return max(0.0, float(mi))


def ground_ethogram(
    events: list[dict[str, Any]],
    ethogram_rows: list[dict[str, Any]],
    *,
    n_perms: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Align detected vocalizations to behavioral windows and test statistical association."""
    aligned_motifs: list[str] = []
    aligned_behaviors: list[str] = []

    for ev in events:
        mid = 0.5 * (float(ev["start_s"]) + float(ev["end_s"]))
        matched_beh = None
        for row in ethogram_rows:
            if row["start_s"] <= mid <= row["end_s"]:
                matched_beh = row["behavior"]
                break
        if matched_beh is not None:
            aligned_motifs.append(str(ev.get("voice_id") or ev.get("call_type") or "unknown"))
            aligned_behaviors.append(matched_beh)

    n = len(aligned_motifs)
    if n == 0:
        return {
            "n_aligned_calls": 0,
            "mutual_information_bits": 0.0,
            "global_p_value": 1.0,
            "associations": [],
            "scope_note": "Quantitative acoustic/statistical correlate — not literal translation.",
            "citation": "Phipson & Smyth (2010); Benjamini & Hochberg (1995)",
        }

    obs_mi = _mi_bits(aligned_motifs, aligned_behaviors)
    rng = np.random.default_rng(seed)
    beh_arr = np.array(aligned_behaviors, dtype=object)

    # Global MI permutation test
    ge_mi = 0
    perm_behs: list[list[str]] = []
    for _ in range(n_perms):
        pb = rng.permutation(beh_arr).tolist()
        perm_behs.append(pb)
        if _mi_bits(aligned_motifs, pb) >= obs_mi - 1e-12:
            ge_mi += 1
    global_p = float((ge_mi + 1) / (n_perms + 1))

    # Per (motif, behavior) pair Lift + exact permutation p-value + BH FDR q-value
    cm = Counter(aligned_motifs)
    cb = Counter(aligned_behaviors)
    cmb = Counter(zip(aligned_motifs, aligned_behaviors))

    pairs = sorted(cmb.items(), key=lambda kv: (-kv[1], kv[0]))
    raw_rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []

    for (motif, beh), obs_cnt in pairs:
        p_m = cm[motif] / n
        p_m_given_b = obs_cnt / max(1, cb[beh])
        lift = p_m_given_b / max(p_m, 1e-12)

        ge_cnt = 0
        for pb in perm_behs:
            c_null = sum(1 for mm, bb in zip(aligned_motifs, pb) if mm == motif and bb == beh)
            if c_null >= obs_cnt:
                ge_cnt += 1
        p_val = float((ge_cnt + 1) / (n_perms + 1))
        raw_ps.append(p_val)
        raw_rows.append({
            "motif": motif,
            "behavior": beh,
            "count": int(obs_cnt),
            "p_motif_given_behavior": round(p_m_given_b, 4),
            "lift": round(lift, 3),
            "p_value": round(p_val, 4),
        })

    q_vals = benjamini_hochberg_fdr(raw_ps)
    for row, qv in zip(raw_rows, q_vals):
        row["q_value_fdr"] = qv
        row["significant_fdr_010"] = bool(qv < 0.10)

    raw_rows.sort(key=lambda r: (r["p_value"], -r["lift"]))
    return {
        "n_aligned_calls": n,
        "mutual_information_bits": round(obs_mi, 4),
        "global_p_value": round(global_p, 4),
        "n_permutations": int(n_perms),
        "associations": raw_rows,
        "scope_note": "Quantitative acoustic/statistical correlate — not literal translation.",
        "citation": "Phipson & Smyth (2010); Benjamini & Hochberg (1995)",
    }
