"""Signature Whistle Discovery (SIGID) & Sakoe–Chiba Banded DTW Clustering (DELPHINUS v2.0.0).

Implements:
  - Time- and frequency-normalized F0 whistle contour extraction
  - Exact symmetric Sakoe–Chiba banded Dynamic Time Warping (Sakoe & Chiba 1978)
  - Silhouette-guided Agglomerative Clustering (safe for N = 0, 1, 2, ...)
  - SIGID repeated-bout criterion (Janik, King, Sayigh & Wells 2013):
    >= 3 stereotyped matches (sim >= 0.78) occurring in bouts with 1–10 s IWI
  - Sub-variant detection (0.62 <= sim < 0.78 linked to a parent signature cluster)
  - Minimum Acoustic Pod Size estimation
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def normalize_contour(contour_pts: Sequence[Sequence[float]], n_points: int = 32) -> np.ndarray:
    """Resample (time, freq_hz) contour to fixed length and normalize frequency scale.

    Returns a (n_points,) float32 vector combining shape (z-scored contour) and
    standardized absolute log-frequency pitch so both contour shape and pitch
    band contribute smoothly to DTW similarity.
    """
    if not contour_pts:
        return np.zeros(n_points, dtype=np.float32)
    arr = np.asarray(contour_pts, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        freqs = arr[:, 1]
    else:
        freqs = arr.reshape(-1)
    freqs = freqs[np.isfinite(freqs) & (freqs > 0)]
    if len(freqs) == 0:
        return np.zeros(n_points, dtype=np.float32)
    if len(freqs) == 1:
        resamp = np.full(n_points, freqs[0], dtype=np.float64)
    else:
        x_old = np.linspace(0.0, 1.0, len(freqs))
        x_new = np.linspace(0.0, 1.0, n_points)
        resamp = np.interp(x_new, x_old, freqs)

    # Log-frequency relative to 8 kHz reference (1 octave = 1.0 unit)
    log_f = np.log2(np.maximum(resamp, 100.0) / 8000.0)
    return log_f.astype(np.float32)


def sakoe_chiba_dtw(a: np.ndarray, b: np.ndarray, band: int = 6) -> float:
    """Symmetric Sakoe–Chiba banded Dynamic Time Warping distance normalized by path length.

    Guarantees:
      - d(a, a) == 0.0
      - d(a, b) == d(b, a)
      - Complexity O(N * band)
    """
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return 0.0
    w = max(int(band), abs(n - m))
    inf = 1e18
    dp = np.full((n + 1, m + 1), inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - w)
        j_hi = min(m, i + w)
        xi = x[i - 1]
        for j in range(j_lo, j_hi + 1):
            cost = abs(xi - y[j - 1])
            prev = dp[i - 1, j - 1]
            if dp[i - 1, j] < prev:
                prev = dp[i - 1, j]
            if dp[i, j - 1] < prev:
                prev = dp[i, j - 1]
            dp[i, j] = cost + prev
    return float(dp[n, m] / max(1, (n + m) / 2.0))


def contour_similarity(a: np.ndarray, b: np.ndarray, band: int = 6) -> float:
    """Convert Sakoe–Chiba DTW distance into a bounded similarity score in (0, 1]."""
    d = sakoe_chiba_dtw(a, b, band=band)
    return float(np.exp(-2.2 * d))


def _check_sigid_bout(onsets: Sequence[float], min_iwi: float = 1.0, max_iwi: float = 10.0) -> bool:
    """Janik et al. (2013) SIGID bout criterion: >= 3 whistles with consecutive IWI in [1, 10] s."""
    ts = sorted(float(t) for t in onsets)
    if len(ts) < 3:
        return False
    run = 1
    for i in range(1, len(ts)):
        gap = ts[i] - ts[i - 1]
        if min_iwi <= gap <= max_iwi:
            run += 1
            if run >= 3:
                return True
        elif gap > max_iwi:
            run = 1
    return False


def discover_signature_whistles(
    events: list[dict[str, Any]],
    *,
    sigid_sim: float = 0.78,
    subvariant_sim: float = 0.62,
    catalog: Any = None,
) -> dict[str, Any]:
    """Cluster whistle contours via Sakoe–Chiba DTW and apply SIGID bout classification.

    Mutates/annotates each event with `voice_id`, `voice_similarity`, and `is_subvariant`.
    """
    whistle_idxs: list[int] = []
    contours: list[np.ndarray] = []

    for idx, ev in enumerate(events):
        ev.setdefault("voice_id", ev.get("call_type", "unknown"))
        ev.setdefault("voice_similarity", None)
        ev.setdefault("is_subvariant", False)
        if ev.get("call_type") in ("tonal_whistle", "overlapping_chorus") and ev.get("contour"):
            norm_c = normalize_contour(ev["contour"])
            if np.any(norm_c != 0):
                whistle_idxs.append(idx)
                contours.append(norm_c)

    n_w = len(whistle_idxs)
    max_overlap = max((int(ev.get("overlap_count", 0)) for ev in events), default=0)

    if n_w == 0:
        return {
            "voices": [],
            "subvariants": [],
            "n_whistles_analyzed": 0,
            "n_signature_candidates": 0,
            "min_pod_size": max(1, max_overlap) if events else 0,
            "citation": "Janik, King, Sayigh & Wells (2013), Marine Mammal Science; Sakoe & Chiba (1978)",
        }

    if n_w == 1:
        ev = events[whistle_idxs[0]]
        matched = catalog.match_contour(contours[0]) if catalog is not None else None
        vid = matched["name"] if matched else "Voice_A"
        ev["voice_id"] = vid
        ev["voice_similarity"] = round(matched["similarity"], 3) if matched else 1.0
        voice = {
            "voice_id": vid,
            "status": "Single Whistle (insufficient for SIGID)",
            "is_sigid": False,
            "count": 1,
            "mean_similarity": 1.0,
            "event_ids": [ev.get("id", "ev_000")],
            "timestamps_s": [ev["start_s"]],
            "template_contour": [round(float(v), 4) for v in contours[0]],
            "catalog_match": matched["name"] if matched else None,
        }
        return {
            "voices": [voice],
            "subvariants": [],
            "n_whistles_analyzed": 1,
            "n_signature_candidates": 0,
            "min_pod_size": max(1, max_overlap),
            "citation": "Janik, King, Sayigh & Wells (2013), Marine Mammal Science; Sakoe & Chiba (1978)",
        }

    # Pairwise DTW distance matrix (symmetric, 0 diagonal)
    dist_mat = np.zeros((n_w, n_w), dtype=np.float64)
    for i in range(n_w):
        for j in range(i + 1, n_w):
            d = sakoe_chiba_dtw(contours[i], contours[j])
            dist_mat[i, j] = d
            dist_mat[j, i] = d

    # Silhouette-guided agglomerative clustering across tight DTW thresholds
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    # Similarity 0.78 corresponds to DTW dist = -ln(0.78)/2.2 ~= 0.113
    default_thr = float(-np.log(sigid_sim) / 2.2)
    best_labels = np.zeros(n_w, dtype=int)
    if n_w == 2:
        best_labels = np.array([0, 0] if dist_mat[0, 1] <= default_thr else [0, 1], dtype=int)
    else:
        best_sil = -2.0
        candidates = [default_thr * 0.8, default_thr, default_thr * 1.25, default_thr * 1.5]
        for thr in candidates:
            cl = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=thr,
                metric="precomputed",
                linkage="average",
            )
            labels = cl.fit_predict(dist_mat)
            n_cl = len(set(labels))
            if 2 <= n_cl < n_w:
                sil = float(silhouette_score(dist_mat, labels, metric="precomputed"))
                if sil > best_sil:
                    best_sil = sil
                    best_labels = labels
        if best_sil < -1.5:
            cl = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=default_thr,
                metric="precomputed",
                linkage="average",
            )
            best_labels = cl.fit_predict(dist_mat)

    # Group clusters by size descending
    clusters: dict[int, list[int]] = {}
    for local_i, lab in enumerate(best_labels):
        clusters.setdefault(int(lab), []).append(local_i)
    ordered_clusters = sorted(clusters.values(), key=lambda idxs: (-len(idxs), events[whistle_idxs[idxs[0]]]["start_s"]))

    voices: list[dict[str, Any]] = []
    subvariants: list[dict[str, Any]] = []
    letter_idx = 0

    def _next_label() -> str:
        nonlocal letter_idx
        abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        name = f"Voice_{abc[letter_idx]}" if letter_idx < len(abc) else f"Voice_{letter_idx + 1}"
        letter_idx += 1
        return name

    # First pass: assign primary voice clusters
    primary_templates: list[tuple[str, np.ndarray]] = []
    for members in ordered_clusters:
        member_contours = [contours[m] for m in members]
        centroid = np.mean(np.stack(member_contours, axis=0), axis=0)
        sims = [contour_similarity(c, centroid) for c in member_contours]
        mean_sim = float(np.mean(sims))
        onsets = [float(events[whistle_idxs[m]]["start_s"]) for m in members]

        # Check if singleton/small cluster is a sub-variant (0.62 <= sim < 0.78) of an existing signature cluster
        if len(members) <= 2 and primary_templates:
            best_parent = None
            best_psim = 0.0
            for pname, ptmpl in primary_templates:
                ps = contour_similarity(centroid, ptmpl)
                if ps > best_psim:
                    best_psim = ps
                    best_parent = pname
            if best_parent is not None and subvariant_sim <= best_psim < sigid_sim:
                sub_id = f"{best_parent}_var"
                for m in members:
                    ev = events[whistle_idxs[m]]
                    ev["voice_id"] = sub_id
                    ev["voice_similarity"] = round(best_psim, 3)
                    ev["is_subvariant"] = True
                subvariants.append({
                    "subvariant_id": sub_id,
                    "parent_voice_id": best_parent,
                    "similarity_to_parent": round(best_psim, 3),
                    "count": len(members),
                    "timestamps_s": sorted(onsets),
                })
                continue

        matched = catalog.match_contour(centroid) if catalog is not None else None
        vid = matched["name"] if matched else _next_label()

        is_sigid = len(members) >= 3 and mean_sim >= sigid_sim and _check_sigid_bout(onsets)
        if is_sigid:
            status = "Candidate Signature Whistle (SIGID)"
        elif len(members) >= 3 and mean_sim >= sigid_sim:
            status = "Clustered Stereotyped Type"
        else:
            status = "Unconfirmed Whistle Cluster"

        for m, sim_val in zip(members, sims):
            ev = events[whistle_idxs[m]]
            ev["voice_id"] = vid
            ev["voice_similarity"] = round(float(sim_val), 3)
            ev["is_subvariant"] = False

        if len(members) >= 2:
            primary_templates.append((vid, centroid))

        voices.append({
            "voice_id": vid,
            "status": status,
            "is_sigid": is_sigid,
            "count": len(members),
            "mean_similarity": round(mean_sim, 3),
            "event_ids": [events[whistle_idxs[m]].get("id", f"ev_{whistle_idxs[m]:03d}") for m in members],
            "timestamps_s": sorted(onsets),
            "template_contour": [round(float(v), 4) for v in centroid],
            "catalog_match": matched["name"] if matched else None,
        })

    n_sig = sum(1 for v in voices if v["is_sigid"])
    n_stereotyped = sum(1 for v in voices if v["count"] >= 3 and v["mean_similarity"] >= sigid_sim)
    min_pod_size = max(n_sig, n_stereotyped, max_overlap, 1 if voices else 0)

    return {
        "voices": voices,
        "subvariants": subvariants,
        "n_whistles_analyzed": n_w,
        "n_signature_candidates": n_sig,
        "min_pod_size": int(min_pod_size),
        "citation": "Janik, King, Sayigh & Wells (2013), Marine Mammal Science; Sakoe & Chiba (1978)",
    }
