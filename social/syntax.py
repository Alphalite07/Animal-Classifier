"""Bioacoustic Syntax, Information Theory, Novelty Detection & 2D Sound Atlas (DELPHINUS v2.0.0).

Implements:
  - Discrete symbolic call sequence encoding
  - First-order Markov transition matrix P(next | prev) (rows sum to 1.0)
  - Top recurring bigrams & trigrams ranked by observed/expected lift
  - Shannon entropy H1, conditional entropy rate H2 (0 <= H2 <= H1 <= log2(K)),
    and normalized redundancy 1 - H2 / log2(K) (Shannon 1948; Kershenbaum et al. 2016)
  - Zipf rank-frequency curve & log-log slope
  - Novelty / unseen-call outlier scoring
  - Pure-NumPy SVD 2D PCA Sound Atlas projection (safe for N = 0, 1, 2, ...)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from social.sigid import normalize_contour


def _event_token(ev: dict[str, Any]) -> str:
    vid = str(ev.get("voice_id") or ev.get("call_type") or "unknown")
    if ev.get("is_vocal_copy"):
        return f"{vid}_copy"
    return vid


def analyze_syntax(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Markov transitions, recurring motifs, Shannon H1/H2, redundancy, and Zipf."""
    ordered = sorted(events, key=lambda e: float(e["start_s"]))
    seq = [_event_token(ev) for ev in ordered]
    n = len(seq)
    vocab = sorted(set(seq))
    k = len(vocab)

    if n == 0 or k == 0:
        return {
            "sequence": [],
            "vocab": [],
            "n_tokens": 0,
            "n_types": 0,
            "h1_bits": 0.0,
            "h2_bits": 0.0,
            "max_entropy_bits": 0.0,
            "redundancy": 0.0,
            "markov": {"labels": [], "matrix": []},
            "motifs": [],
            "zipf": {"ranks": [], "counts": [], "labels": [], "slope": 0.0},
            "citation": "Shannon (1948); Kershenbaum et al. (2016), Biological Reviews",
        }

    counts = Counter(seq)
    probs = np.array([counts[t] / n for t in vocab], dtype=np.float64)
    h1 = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-15))))
    max_h = float(np.log2(k)) if k >= 2 else 0.0

    # Conditional entropy rate H2 using circular transitions so marginal P(X_t) == P(X_{t+1}) == P_unigram,
    # guaranteeing the exact information-theoretic bound 0 <= H2 <= H1 <= log2(K) for all finite N >= 1.
    if n >= 2 and k >= 2:
        circ_pairs = Counter((seq[i], seq[(i + 1) % n]) for i in range(n))
        h2 = 0.0
        for (a, b), c_ab in circ_pairs.items():
            p_ab = c_ab / n
            p_b_given_a = c_ab / counts[a]
            h2 -= p_ab * float(np.log2(max(p_b_given_a, 1e-15)))
        h2 = max(0.0, min(h2, h1))
    else:
        h2 = 0.0

    redundancy = float(1.0 - (h2 / max_h)) if max_h > 1e-9 else 0.0
    redundancy = max(0.0, min(1.0, redundancy))

    # Observed (non-circular) first-order Markov transition matrix P(next | prev)
    v_idx = {tok: i for i, tok in enumerate(vocab)}
    trans = np.zeros((k, k), dtype=np.float64)
    for i in range(n - 1):
        trans[v_idx[seq[i]], v_idx[seq[i + 1]]] += 1.0
    markov_rows: list[list[float]] = []
    for i in range(k):
        row_sum = float(trans[i].sum())
        if row_sum > 0:
            row = trans[i] / row_sum
        else:
            # Terminal absorbing state (only appeared at final index): uniform fallback so rows always sum to 1.0
            row = np.full(k, 1.0 / k, dtype=np.float64)
        markov_rows.append([round(float(v), 4) for v in row])

    # Top recurring bigrams & trigrams ranked by observed/expected lift
    motifs: list[dict[str, Any]] = []
    if n >= 2:
        bi_counts = Counter((seq[i], seq[i + 1]) for i in range(n - 1))
        for (a, b), cnt in bi_counts.items():
            if cnt >= 2:
                expected = max(1e-9, (n - 1) * (counts[a] / n) * (counts[b] / n))
                motifs.append({
                    "ngram": [a, b],
                    "label": f"{a} -> {b}",
                    "order": 2,
                    "count": int(cnt),
                    "lift": round(float(cnt / expected), 2),
                })
    if n >= 3:
        tri_counts = Counter((seq[i], seq[i + 1], seq[i + 2]) for i in range(n - 2))
        for (a, b, c), cnt in tri_counts.items():
            if cnt >= 2:
                expected = max(1e-9, (n - 2) * (counts[a] / n) * (counts[b] / n) * (counts[c] / n))
                motifs.append({
                    "ngram": [a, b, c],
                    "label": f"{a} -> {b} -> {c}",
                    "order": 3,
                    "count": int(cnt),
                    "lift": round(float(cnt / expected), 2),
                })
    motifs.sort(key=lambda m: (-m["lift"], -m["count"], m["label"]))

    # Zipf rank-frequency & log-log slope
    ranked = counts.most_common()
    ranks = list(range(1, len(ranked) + 1))
    zipf_counts = [int(c) for _tok, c in ranked]
    zipf_labels = [tok for tok, _c in ranked]
    slope = 0.0
    if len(ranks) >= 2:
        lr = np.log10(np.array(ranks, dtype=np.float64))
        lc = np.log10(np.array(zipf_counts, dtype=np.float64))
        lr_c = lr - lr.mean()
        denom = float(np.sum(lr_c ** 2))
        slope = float(np.sum(lr_c * (lc - lc.mean())) / denom) if denom > 0 else 0.0

    return {
        "sequence": seq,
        "vocab": vocab,
        "n_tokens": int(n),
        "n_types": int(k),
        "h1_bits": round(h1, 4),
        "h2_bits": round(h2, 4),
        "max_entropy_bits": round(max_h, 4),
        "redundancy": round(redundancy, 4),
        "markov": {"labels": vocab, "matrix": markov_rows},
        "motifs": motifs[:10],
        "zipf": {
            "ranks": ranks,
            "counts": zipf_counts,
            "labels": zipf_labels,
            "slope": round(slope, 3),
        },
        "citation": "Shannon (1948); Kershenbaum et al. (2016), Biological Reviews",
    }


def _event_feature_vector(ev: dict[str, Any]) -> np.ndarray:
    contour = normalize_contour(ev.get("contour", []), n_points=16) if ev.get("contour") else np.zeros(16, dtype=np.float32)
    dur = np.log1p(max(0.0, float(ev.get("duration_ms", 0.0))))
    f_min = np.log2(max(100.0, float(ev.get("f_min_hz", 1000.0))) / 8000.0)
    f_max = np.log2(max(100.0, float(ev.get("f_max_hz", 1000.0))) / 8000.0)
    f_peak = np.log2(max(100.0, float(ev.get("f_peak_hz", 1000.0))) / 8000.0)
    pr = np.log1p(max(0.0, float(ev.get("pulse_rate_hz", 0.0))))
    ici = np.log1p(max(0.0, float(ev.get("ici_median_ms") or 0.0)))
    ov = float(ev.get("overlap_count", 0))
    return np.concatenate([contour, np.array([dur, f_min, f_max, f_peak, pr, ici, ov], dtype=np.float32)])


def detect_novelty_and_atlas(events: list[dict[str, Any]], *, top_k: int = 5) -> dict[str, Any]:
    """Compute pure-NumPy 2D PCA Sound Atlas coordinates and novelty outlier scores."""
    n = len(events)
    if n == 0:
        return {"atlas": [], "novel_calls": [], "explained_variance_ratio": [0.0, 0.0]}

    X = np.stack([_event_feature_vector(ev) for ev in events], axis=0).astype(np.float64)
    X = np.where(np.isfinite(X), X, 0.0)

    # Standardize columns safely
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Z = (X - mu) / sd

    # Deterministic 2D PCA via SVD (safe for N = 1, 2, 3+)
    if n == 1:
        coords = np.zeros((1, 2), dtype=np.float64)
        evr = [0.0, 0.0]
    else:
        u, s, _vt = np.linalg.svd(Z, full_matrices=False)
        proj = u * s
        coords = np.zeros((n, 2), dtype=np.float64)
        coords[:, 0] = proj[:, 0]
        if proj.shape[1] >= 2:
            coords[:, 1] = proj[:, 1]
        tot_var = float(np.sum(s ** 2)) + 1e-12
        evr = [
            round(float((s[0] ** 2) / tot_var), 3) if len(s) >= 1 else 0.0,
            round(float((s[1] ** 2) / tot_var), 3) if len(s) >= 2 else 0.0,
        ]

    # Novelty score: distance to voice-group centroid (or k-NN distance for singletons)
    by_group: dict[str, list[int]] = defaultdict(list)
    for i, ev in enumerate(events):
        by_group[str(ev.get("voice_id") or ev.get("call_type") or "unknown")].append(i)

    raw_dists = np.zeros(n, dtype=np.float64)
    for i in range(n):
        grp = by_group[str(events[i].get("voice_id") or events[i].get("call_type") or "unknown")]
        if len(grp) >= 2:
            centroid = Z[grp].mean(axis=0)
            raw_dists[i] = float(np.linalg.norm(Z[i] - centroid))
        elif n >= 2:
            dists = np.linalg.norm(Z - Z[i], axis=1)
            dists[i] = np.inf
            raw_dists[i] = float(np.min(dists))
        else:
            raw_dists[i] = 0.0

    max_d = float(np.max(raw_dists)) if n > 0 else 1.0
    norm_nov = raw_dists / max(max_d, 1e-6) if max_d > 1e-6 else np.zeros(n, dtype=np.float64)

    atlas: list[dict[str, Any]] = []
    for i, ev in enumerate(events):
        atlas.append({
            "event_id": ev.get("id", f"ev_{i:03d}"),
            "x": round(float(coords[i, 0]), 4),
            "y": round(float(coords[i, 1]), 4),
            "start_s": ev["start_s"],
            "end_s": ev["end_s"],
            "voice_id": str(ev.get("voice_id") or ev.get("call_type") or "unknown"),
            "call_type": str(ev.get("call_type") or "unknown"),
            "plain_name": ev.get("plain_name", ev.get("call_type", "")),
            "f_peak_hz": ev.get("f_peak_hz", 0.0),
            "novelty_score": round(float(norm_nov[i]), 3),
        })

    novel_calls = sorted(atlas, key=lambda a: (-a["novelty_score"], a["start_s"]))[:top_k]
    return {
        "atlas": atlas,
        "novel_calls": novel_calls,
        "explained_variance_ratio": evr,
    }
