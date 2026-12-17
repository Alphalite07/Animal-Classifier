"""Decentralized Acoustic Pod Passports & Cross-Deployment Comparator (DELPHINUS v2.0.0).

Exports a compact (< 25 KB, zero raw audio) `.passport.json` containing:
  - Schema version 2.0.0 & deployment metadata (ocean basin, date, SR, duration, health)
  - Discovered SIGID normalized F0 contours & summary statistics
  - Linguistic fingerprint (H1, H2, redundancy, Zipf slope, MI decay preference)
  - Deterministic SHA-256 content digest

Comparing 2+ Passports enables privacy-safe, bandwidth-free:
  - Cross-Deployment Individual Re-Identification (pairwise Sakoe–Chiba DTW matches)
  - Cross-Pod Dialect Distance Matrix
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Sequence

import numpy as np

from social.sigid import contour_similarity


def build_pod_passport(
    intel: dict[str, Any],
    *,
    deployment_name: str = "recording",
    ocean_basin: str | None = None,
    sample_rate: int = 48000,
    audio_health: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a compact (< 25 KB, zero raw audio) Acoustic Pod Passport."""
    voices_compact = [
        {
            "voice_id": v["voice_id"],
            "status": v["status"],
            "is_sigid": bool(v["is_sigid"]),
            "count": int(v["count"]),
            "mean_similarity": float(v["mean_similarity"]),
            "template_contour": [round(float(x), 4) for x in v.get("template_contour", [])[:32]],
        }
        for v in intel.get("sigid", {}).get("voices", [])[:24]
    ]

    ling = intel.get("linguistics") or intel.get("syntax") or {}
    mi_decay = ling.get("mi_decay") or {}
    payload: dict[str, Any] = {
        "schema": "delphinus-pod-passport",
        "version": "2.0.0",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "deployment": {
            "name": str(deployment_name)[:120],
            "ocean_basin": ocean_basin or "unspecified",
            "sample_rate_hz": int(sample_rate),
            "duration_s": float(intel.get("duration_s", 0.0)),
            "n_events": int(intel.get("n_events", 0)),
            "min_pod_size": int(intel.get("sigid", {}).get("min_pod_size", 0)),
            "snr_db": audio_health.get("snr_db") if isinstance(audio_health, dict) else None,
        },
        "repertoire_counts": dict(intel.get("repertoire_counts", {})),
        "voices": voices_compact,
        "linguistic_fingerprint": {
            "h1_bits": float(ling.get("h1_bits", 0.0)),
            "h2_bits": float(ling.get("h2_bits", 0.0)),
            "redundancy": float(ling.get("redundancy", 0.0)),
            "zipf_slope": float((ling.get("zipf") or {}).get("slope", 0.0)),
            "mi_preferred_model": (mi_decay.get("fits") or {}).get("preferred_model", "insufficient_signal"),
            "turn_taking_p_value": float(
                (intel.get("conversations", {}).get("permutation_test") or {}).get("p_value", 1.0)
            ),
        },
        "scope_note": "Contains zero raw audio. Quantitative acoustic/statistical correlates — not literal translation.",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def compare_passports(
    passports: Sequence[dict[str, Any]],
    *,
    reid_threshold: float = 0.78,
) -> dict[str, Any]:
    """Compare 2+ Acoustic Pod Passports for cross-deployment re-ID and dialect distance."""
    n = len(passports)
    if n < 2:
        raise ValueError("Provide at least 2 Pod Passports to compare")

    names = [str(p.get("deployment", {}).get("name") or f"passport_{i}") for i, p in enumerate(passports)]
    matches: list[dict[str, Any]] = []
    dist_matrix = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        vi = passports[i].get("voices", [])
        for j in range(i + 1, n):
            vj = passports[j].get("voices", [])
            pair_sims: list[float] = []
            for a in vi:
                ca = np.asarray(a.get("template_contour", []), dtype=np.float32)
                if len(ca) == 0:
                    continue
                best_b = None
                best_sim = 0.0
                for b in vj:
                    cb = np.asarray(b.get("template_contour", []), dtype=np.float32)
                    if len(cb) == 0:
                        continue
                    sim = contour_similarity(ca, cb)
                    if sim > best_sim:
                        best_sim = sim
                        best_b = b
                pair_sims.append(best_sim)
                if best_b is not None and best_sim >= reid_threshold:
                    matches.append({
                        "deployment_a": names[i],
                        "voice_a": a["voice_id"],
                        "deployment_b": names[j],
                        "voice_b": best_b["voice_id"],
                        "dtw_similarity": round(float(best_sim), 4),
                    })

            # Symmetric dialect distance combining contour dissimilarity + linguistic fingerprint delta
            contour_dist = (1.0 - float(np.mean(pair_sims))) if pair_sims else 0.5
            li = passports[i].get("linguistic_fingerprint", {})
            lj = passports[j].get("linguistic_fingerprint", {})
            ling_vec_i = np.array([float(li.get("h1_bits", 0.0)), float(li.get("redundancy", 0.0)), float(li.get("zipf_slope", 0.0))])
            ling_vec_j = np.array([float(lj.get("h1_bits", 0.0)), float(lj.get("redundancy", 0.0)), float(lj.get("zipf_slope", 0.0))])
            ling_dist = float(np.linalg.norm(ling_vec_i - ling_vec_j)) / (1.0 + float(np.linalg.norm(ling_vec_i)) + float(np.linalg.norm(ling_vec_j)))
            # If both passports have identical contours & fingerprints -> exact 0.0 distance
            d_ij = round(0.75 * contour_dist + 0.25 * ling_dist, 4)
            if contour_dist < 1e-6 and ling_dist < 1e-6:
                d_ij = 0.0
            dist_matrix[i, j] = d_ij
            dist_matrix[j, i] = d_ij

    matches.sort(key=lambda m: -m["dtw_similarity"])
    return {
        "n_passports": n,
        "deployments": names,
        "reid_threshold": float(reid_threshold),
        "reid_matches": matches,
        "n_reid_matches": len(matches),
        "dialect_distance_matrix": dist_matrix.tolist(),
    }
