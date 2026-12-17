"""Formal Language-Law & Information Theory Suite (DELPHINUS v2.0.0).

Computes four rigorous quantitative-linguistics analyses on discrete cetacean
vocalization sequences:
  1. Markov transitions, recurring motifs & Shannon information theory
     (H1, H2, normalized redundancy; Shannon 1948; Kershenbaum et al. 2016)
  2. Zipf's Law of Brevity (Spearman rho & p-value between token frequency and
     mean token duration; Ferrer-i-Cancho et al. 2013)
  3. Menzerath–Altmann Law (bout length vs. mean constituent call duration;
     Altmann 1980)
  4. Long-Range Mutual Information Decay I(lag=k) (Sainburg et al. 2019):
     bias-corrected MI (observed - shuffled baseline, clamped >= 0) with
     Exponential a*exp(-b*k) vs. Power-law a*k^(-b) R^2 and AIC comparison.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

from social.syntax import analyze_syntax


def _mutual_information_bits(x: Sequence[str], y: Sequence[str]) -> float:
    """Empirical mutual information I(X; Y) in bits (>= 0)."""
    n = min(len(x), len(y))
    if n == 0:
        return 0.0
    cx = Counter(x[:n])
    cy = Counter(y[:n])
    cxy = Counter(zip(x[:n], y[:n]))
    mi = 0.0
    for (a, b), cab in cxy.items():
        p_xy = cab / n
        p_x = cx[a] / n
        p_y = cy[b] / n
        ratio = p_xy / max(p_x * p_y, 1e-15)
        if ratio > 0:
            mi += p_xy * float(np.log2(ratio))
    return max(0.0, float(mi))


def compute_zipf_brevity(events: list[dict[str, Any]], seq: Sequence[str]) -> dict[str, Any]:
    """Zipf's Law of Brevity: Spearman correlation between token frequency and mean duration."""
    by_tok: dict[str, list[float]] = defaultdict(list)
    for ev, tok in zip(events, seq):
        dur_ms = float(ev.get("duration_ms") or max(1.0, (float(ev.get("end_s", 0.0)) - float(ev.get("start_s", 0.0))) * 1000.0))
        by_tok[tok].append(dur_ms)

    points = [
        {"token": tok, "count": len(durs), "mean_duration_ms": round(float(np.mean(durs)), 1)}
        for tok, durs in sorted(by_tok.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]
    if len(points) < 3:
        return {
            "n_types": len(points),
            "spearman_rho": None,
            "p_value": None,
            "supports_brevity": False,
            "points": points,
            "note": "Need >= 3 distinct vocal types to compute Zipf brevity correlation.",
            "citation": "Zipf (1949); Ferrer-i-Cancho et al. (2013)",
        }

    counts = np.array([p["count"] for p in points], dtype=np.float64)
    durs = np.array([p["mean_duration_ms"] for p in points], dtype=np.float64)
    if np.std(counts) < 1e-12 or np.std(durs) < 1e-12:
        rho, pval = 0.0, 1.0
    else:
        res = spearmanr(counts, durs)
        rho = float(res.statistic) if np.isfinite(res.statistic) else 0.0
        pval = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0

    return {
        "n_types": len(points),
        "spearman_rho": round(rho, 4),
        "p_value": round(pval, 4),
        "supports_brevity": bool(rho < 0 and pval < 0.05),
        "points": points,
        "note": "Negative rho indicates higher-frequency vocal types have shorter mean duration.",
        "citation": "Zipf (1949); Ferrer-i-Cancho et al. (2013)",
    }


def compute_menzerath_altmann(events: list[dict[str, Any]], *, bout_gap_s: float = 3.0) -> dict[str, Any]:
    """Menzerath–Altmann Law: bout length (tokens) vs. mean constituent call duration."""
    ordered = sorted(events, key=lambda e: float(e["start_s"]))
    if not ordered:
        return {
            "n_bouts": 0,
            "spearman_rho": None,
            "p_value": None,
            "power_slope": None,
            "bouts": [],
            "note": "No vocalizations to segment into bouts.",
            "citation": "Menzerath (1954); Altmann (1980)",
        }

    # Segment into bouts separated by gaps > bout_gap_s
    bouts_raw: list[list[dict[str, Any]]] = [[ordered[0]]]
    for ev in ordered[1:]:
        prev = bouts_raw[-1][-1]
        gap = float(ev["start_s"]) - float(prev["end_s"])
        if gap <= bout_gap_s:
            bouts_raw[-1].append(ev)
        else:
            bouts_raw.append([ev])

    bouts = []
    for idx, b in enumerate(bouts_raw):
        durs = [
            float(e.get("duration_ms") or max(1.0, (float(e["end_s"]) - float(e["start_s"])) * 1000.0))
            for e in b
        ]
        bouts.append({
            "bout_id": idx,
            "n_calls": len(b),
            "mean_call_duration_ms": round(float(np.mean(durs)), 1),
            "start_s": round(float(b[0]["start_s"]), 2),
            "end_s": round(float(b[-1]["end_s"]), 2),
        })

    if len(bouts) < 3:
        return {
            "n_bouts": len(bouts),
            "spearman_rho": None,
            "p_value": None,
            "power_slope": None,
            "bouts": bouts,
            "note": "Need >= 3 bouts to fit Menzerath–Altmann relationship.",
            "citation": "Menzerath (1954); Altmann (1980)",
        }

    lens = np.array([b["n_calls"] for b in bouts], dtype=np.float64)
    durs = np.array([b["mean_call_duration_ms"] for b in bouts], dtype=np.float64)
    if np.std(lens) < 1e-12 or np.std(durs) < 1e-12:
        rho, pval, slope = 0.0, 1.0, 0.0
    else:
        res = spearmanr(lens, durs)
        rho = float(res.statistic) if np.isfinite(res.statistic) else 0.0
        pval = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
        lx = np.log(np.maximum(lens, 1.0))
        ly = np.log(np.maximum(durs, 1.0))
        lx_c = lx - lx.mean()
        denom = float(np.sum(lx_c ** 2))
        slope = float(np.sum(lx_c * (ly - ly.mean())) / denom) if denom > 0 else 0.0

    return {
        "n_bouts": len(bouts),
        "spearman_rho": round(rho, 4),
        "p_value": round(pval, 4),
        "power_slope": round(slope, 4),
        "bouts": bouts,
        "note": "Negative slope / rho indicates longer bouts contain shorter constituent calls.",
        "citation": "Menzerath (1954); Altmann (1980)",
    }


def _fit_decay_models(lags: np.ndarray, mi_vals: np.ndarray) -> dict[str, Any]:
    """Fit Exponential a*exp(-b*k) vs. Power-law a*k^(-b) and report R^2 and AIC."""
    n = len(lags)
    if n < 3 or float(np.max(mi_vals)) <= 1e-9:
        return {
            "exponential": {"a": 0.0, "b": 0.0, "r2": 0.0, "aic": None, "pred": [0.0] * n},
            "power_law": {"a": 0.0, "b": 0.0, "r2": 0.0, "aic": None, "pred": [0.0] * n},
            "preferred_model": "insufficient_signal",
        }

    def exp_fn(k, a, b):
        return a * np.exp(-b * k)

    def pow_fn(k, a, b):
        return a * np.power(k, -b)

    ss_tot = float(np.sum((mi_vals - np.mean(mi_vals)) ** 2)) + 1e-12
    p0 = [float(max(mi_vals[0], 1e-3)), 0.4]

    def _fit_one(fn):
        try:
            popt, _ = curve_fit(fn, lags, mi_vals, p0=p0, bounds=([0.0, 0.0], [10.0, 10.0]), maxfev=2000)
            pred = fn(lags, *popt)
        except Exception:
            popt = np.array([float(np.mean(mi_vals)), 0.0])
            pred = np.full(n, float(np.mean(mi_vals)))
        ss_res = float(np.sum((mi_vals - pred) ** 2))
        r2 = float(1.0 - ss_res / ss_tot)
        # Gaussian-residual AIC with k_params = 2 (a, b)
        aic = float(n * np.log(max(ss_res / n, 1e-12)) + 2 * 2)
        return {
            "a": round(float(popt[0]), 4),
            "b": round(float(popt[1]), 4),
            "r2": round(r2, 4),
            "aic": round(aic, 2),
            "pred": [round(float(v), 5) for v in pred],
        }

    exp_res = _fit_one(exp_fn)
    pow_res = _fit_one(pow_fn)
    preferred = "exponential" if (exp_res["aic"] or 0.0) <= (pow_res["aic"] or 0.0) else "power_law"
    return {"exponential": exp_res, "power_law": pow_res, "preferred_model": preferred}


def compute_mi_decay(
    seq: Sequence[str],
    *,
    max_lag: int = 10,
    n_shuffles: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Sainburg et al. (2019) bias-corrected long-range Mutual Information decay I(lag=k)."""
    n = len(seq)
    k_max = min(int(max_lag), max(0, n // 2))
    sample_warning = (
        f"Small sequence (N = {n} < 30 tokens): MI decay model comparison is exploratory only."
        if n < 30
        else None
    )
    if k_max < 1 or len(set(seq)) < 2:
        return {
            "lags": [],
            "mi_raw_bits": [],
            "mi_shuffled_bits": [],
            "mi_corrected_bits": [],
            "fits": _fit_decay_models(np.zeros(0), np.zeros(0)),
            "sample_size_warning": sample_warning,
            "citation": "Sainburg, Theilman, Thielk & Gentner (2019), Nature Communications",
        }

    rng = np.random.default_rng(seed)
    seq_arr = np.array(list(seq), dtype=object)
    lags = list(range(1, k_max + 1))
    mi_raw: list[float] = []
    mi_shuf: list[float] = []
    mi_corr: list[float] = []

    for lag in lags:
        raw = _mutual_information_bits(seq[:-lag], seq[lag:])
        shuf_vals = []
        for _ in range(n_shuffles):
            perm = rng.permutation(seq_arr).tolist()
            shuf_vals.append(_mutual_information_bits(perm[:-lag], perm[lag:]))
        base = float(np.mean(shuf_vals))
        corr = max(0.0, raw - base)
        mi_raw.append(round(raw, 5))
        mi_shuf.append(round(base, 5))
        mi_corr.append(round(corr, 5))

    fits = _fit_decay_models(np.array(lags, dtype=np.float64), np.array(mi_corr, dtype=np.float64))
    return {
        "lags": lags,
        "mi_raw_bits": mi_raw,
        "mi_shuffled_bits": mi_shuf,
        "mi_corrected_bits": mi_corr,
        "fits": fits,
        "sample_size_warning": sample_warning,
        "citation": "Sainburg, Theilman, Thielk & Gentner (2019), Nature Communications",
    }


def analyze_linguistics(events: list[dict[str, Any]], *, max_lag: int = 10) -> dict[str, Any]:
    """Run the complete DELPHINUS v2.0.0 quantitative-linguistics & information-theory suite."""
    ordered = sorted(events, key=lambda e: float(e["start_s"]))
    syntax = analyze_syntax(ordered)
    seq = syntax["sequence"]
    zipf_brevity = compute_zipf_brevity(ordered, seq)
    menzerath = compute_menzerath_altmann(ordered)
    mi_decay = compute_mi_decay(seq, max_lag=max_lag)
    return {
        **syntax,
        "zipf_brevity": zipf_brevity,
        "menzerath_altmann": menzerath,
        "mi_decay": mi_decay,
        "scope_note": "Quantitative acoustic/statistical correlate — not literal translation.",
    }
