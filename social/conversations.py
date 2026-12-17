"""Turn-Taking Conversations, Vocal Copying & Shuffled-Interval Permutation Test (DELPHINUS v2.0.0).

Implements:
  - Call-and-response pair detection for inter-call gap dt in [0.15 s, 3.0 s]
  - Vocal copying / contour matching (King & Janik 2013, PNAS) when DTW sim >= 0.80
  - Directed Pod Social Interaction Graph + Gephi/Cytoscape GraphML export
  - Shuffled-interval permutation null test (500–1000 iterations) reporting
    observed_exchanges, null_mean, null_std, z_score, and empirical p_value
  - Evidence-backed Pod Activity Transcript (zero fabricated English dialogue)
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from social.sigid import contour_similarity, normalize_contour


def _count_exchanges_from_intervals(
    starts: np.ndarray,
    durations: np.ndarray,
    min_gap_s: float,
    max_gap_s: float,
) -> int:
    if len(starts) < 2:
        return 0
    order = np.argsort(starts)
    s = starts[order]
    e = s + durations[order]
    gaps = s[1:] - e[:-1]
    return int(np.sum((gaps >= min_gap_s) & (gaps <= max_gap_s)))


def run_turn_taking_permutation_test(
    events: list[dict[str, Any]],
    duration_s: float,
    *,
    min_gap_s: float = 0.15,
    max_gap_s: float = 3.0,
    n_perms: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Test whether observed turn-taking exchanges exceed an independent-onset null."""
    n = len(events)
    if n < 2:
        return {
            "observed_exchanges": 0,
            "null_mean": 0.0,
            "null_std": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
            "n_permutations": int(n_perms),
            "significant_005": False,
            "note": "Need >= 2 vocalizations to run turn-taking permutation test.",
        }

    starts = np.array([float(ev["start_s"]) for ev in events], dtype=np.float64)
    durs = np.array([max(0.05, float(ev["end_s"]) - float(ev["start_s"])) for ev in events], dtype=np.float64)
    obs = _count_exchanges_from_intervals(starts, durs, min_gap_s, max_gap_s)

    span = max(float(duration_s), float(np.max(starts + durs)), float(np.sum(durs)) * 1.5, 5.0)
    rng = np.random.default_rng(seed)
    null_counts = np.empty(n_perms, dtype=np.float64)
    max_start = np.maximum(0.0, span - durs)

    for k in range(n_perms):
        rand_starts = rng.uniform(0.0, max_start)
        null_counts[k] = _count_exchanges_from_intervals(rand_starts, durs, min_gap_s, max_gap_s)

    null_mean = float(np.mean(null_counts))
    null_std = float(np.std(null_counts))
    z_score = float((obs - null_mean) / null_std) if null_std > 1e-9 else (0.0 if obs <= null_mean else 5.0)
    # Empirical one-sided p-value with Phipson-Smyth +1 correction
    p_value = float((1 + int(np.sum(null_counts >= obs))) / (n_perms + 1))

    return {
        "observed_exchanges": int(obs),
        "null_mean": round(null_mean, 3),
        "null_std": round(null_std, 3),
        "z_score": round(z_score, 3),
        "p_value": round(p_value, 4),
        "n_permutations": int(n_perms),
        "significant_005": bool(p_value < 0.05),
        "note": (
            f"Empirical one-sided permutation test ({n_perms} uniform-onset null shuffles, "
            f"gap window {min_gap_s:.2f}–{max_gap_s:.1f} s)."
        ),
    }


def analyze_conversations(
    events: list[dict[str, Any]],
    duration_s: float,
    *,
    min_gap_s: float = 0.15,
    max_gap_s: float = 3.0,
    copy_sim: float = 0.80,
    n_perms: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Detect call-and-response exchanges, vocal copying, directed social graph & transcript."""
    ordered = sorted(events, key=lambda e: float(e["start_s"]))
    norm_contours = [
        normalize_contour(ev.get("contour", [])) if ev.get("contour") else None
        for ev in ordered
    ]

    exchanges: list[dict[str, Any]] = []
    vocal_copies: list[dict[str, Any]] = []
    edge_latencies: dict[tuple[str, str], list[float]] = defaultdict(list)
    edge_copies: dict[tuple[str, str], int] = defaultdict(int)
    node_counts: dict[str, int] = defaultdict(int)

    for ev in ordered:
        ev["is_vocal_copy"] = False
        ev["reply_latency_s"] = None
        ev["copy_similarity"] = None
        node_counts[str(ev.get("voice_id") or ev.get("call_type") or "unknown")] += 1

    for i in range(len(ordered) - 1):
        a = ordered[i]
        b = ordered[i + 1]
        gap = float(b["start_s"]) - float(a["end_s"])
        if min_gap_s <= gap <= max_gap_s:
            src = str(a.get("voice_id") or a.get("call_type") or "unknown")
            dst = str(b.get("voice_id") or b.get("call_type") or "unknown")
            sim = None
            is_copy = False
            if norm_contours[i] is not None and norm_contours[i + 1] is not None:
                sim = contour_similarity(norm_contours[i], norm_contours[i + 1])
                if sim >= copy_sim:
                    is_copy = True
                    b["is_vocal_copy"] = True
                    b["copy_similarity"] = round(sim, 3)

            b["reply_latency_s"] = round(gap, 3)
            ex = {
                "from_event": a.get("id", f"ev_{i:03d}"),
                "to_event": b.get("id", f"ev_{i+1:03d}"),
                "from_voice": src,
                "to_voice": dst,
                "from_start_s": a["start_s"],
                "to_start_s": b["start_s"],
                "latency_s": round(gap, 3),
                "is_vocal_copy": is_copy,
                "contour_similarity": round(sim, 3) if sim is not None else None,
            }
            exchanges.append(ex)
            if is_copy:
                vocal_copies.append(ex)
            edge_latencies[(src, dst)].append(gap)
            if is_copy:
                edge_copies[(src, dst)] += 1

    # Directed social graph
    edge_list: list[dict[str, Any]] = []
    out_deg: dict[str, int] = defaultdict(int)
    in_deg: dict[str, int] = defaultdict(int)
    for (src, dst), lats in sorted(edge_latencies.items(), key=lambda kv: -len(kv[1])):
        edge_list.append({
            "source": src,
            "target": dst,
            "count": len(lats),
            "mean_latency_s": round(float(np.mean(lats)), 3),
            "vocal_copies": int(edge_copies.get((src, dst), 0)),
        })
        out_deg[src] += len(lats)
        in_deg[dst] += len(lats)

    n_nodes = max(1, len(node_counts))
    nodes = [
        {
            "id": nid,
            "label": nid,
            "count": cnt,
            "in_degree": int(in_deg.get(nid, 0)),
            "out_degree": int(out_deg.get(nid, 0)),
            "degree_centrality": round((in_deg.get(nid, 0) + out_deg.get(nid, 0)) / max(1, 2 * len(exchanges)), 3)
            if exchanges
            else 0.0,
        }
        for nid, cnt in sorted(node_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    non_self = {(e["source"], e["target"]) for e in edge_list if e["source"] != e["target"]}
    recip = sum(1 for (u, v) in non_self if (v, u) in non_self)
    reciprocity = round(recip / len(non_self), 3) if non_self else 0.0

    perm = run_turn_taking_permutation_test(
        ordered, duration_s, min_gap_s=min_gap_s, max_gap_s=max_gap_s, n_perms=n_perms, seed=seed
    )

    # Evidence-backed chronological Pod Activity Transcript (zero fake English translation)
    transcript: list[dict[str, Any]] = []
    for ev in ordered:
        vid = str(ev.get("voice_id") or ev.get("call_type") or "unknown")
        ctype = str(ev.get("call_type") or "unknown")
        cues: list[str] = [f"{ev.get('f_peak_hz', 0) / 1000.0:.1f} kHz peak", f"{ev.get('duration_ms', 0):.0f} ms"]
        if ev.get("ici_median_ms") is not None:
            cues.append(f"ICI {ev['ici_median_ms']:.1f} ms")
        if ev.get("reply_latency_s") is not None:
            cues.append(f"reply +{ev['reply_latency_s']:.2f} s")
        if ev.get("is_vocal_copy"):
            cues.append(f"vocal copy (DTW sim {ev.get('copy_similarity', 0):.2f}; King & Janik 2013)")

        transcript.append({
            "event_id": ev.get("id", ""),
            "start_s": ev["start_s"],
            "end_s": ev["end_s"],
            "voice_id": vid,
            "call_type": ctype,
            "plain_name": ev.get("plain_name", ctype),
            "confidence": ev.get("confidence", 0.0),
            "reply_latency_s": ev.get("reply_latency_s"),
            "is_vocal_copy": bool(ev.get("is_vocal_copy")),
            "evidence": " · ".join(cues),
            "literature_cue": ev.get("context", ""),
            "citation": ev.get("citation", ""),
            "scope_note": "Literature-grounded acoustic correlate — not literal translation.",
        })

    return {
        "exchanges": exchanges,
        "n_exchanges": len(exchanges),
        "vocal_copies": vocal_copies,
        "n_vocal_copies": len(vocal_copies),
        "permutation_test": perm,
        "graph": {
            "nodes": nodes,
            "edges": edge_list,
            "n_nodes": len(nodes),
            "n_edges": len(edge_list),
            "reciprocity_index": reciprocity,
            "density": round(len(non_self) / max(1, n_nodes * (n_nodes - 1)), 3) if n_nodes > 1 else 0.0,
        },
        "transcript": transcript,
        "citation": "King & Janik (2013), PNAS; Janik et al. (2013)",
    }


def to_graphml(graph: dict[str, Any]) -> str:
    """Serialize directed Pod Social Interaction Graph to standard GraphML XML (Gephi/Cytoscape/NetworkX)."""
    ns = "http://graphml.graphdrawing.org/xmlns"
    ET.register_namespace("", ns)
    root = ET.Element(f"{{{ns}}}graphml")

    for kid, for_what, name, attr_type in [
        ("d0", "node", "label", "string"),
        ("d1", "node", "count", "int"),
        ("d2", "node", "degree_centrality", "double"),
        ("d3", "edge", "weight", "int"),
        ("d4", "edge", "mean_latency_s", "double"),
        ("d5", "edge", "vocal_copies", "int"),
    ]:
        ET.SubElement(
            root,
            f"{{{ns}}}key",
            {"id": kid, "for": for_what, "attr.name": name, "attr.type": attr_type},
        )

    g_el = ET.SubElement(root, f"{{{ns}}}graph", {"id": "delphinus_pod_social", "edgedefault": "directed"})
    for node in graph.get("nodes", []):
        n_el = ET.SubElement(g_el, f"{{{ns}}}node", {"id": str(node["id"])})
        d0 = ET.SubElement(n_el, f"{{{ns}}}data", {"key": "d0"})
        d0.text = str(node.get("label", node["id"]))
        d1 = ET.SubElement(n_el, f"{{{ns}}}data", {"key": "d1"})
        d1.text = str(int(node.get("count", 0)))
        d2 = ET.SubElement(n_el, f"{{{ns}}}data", {"key": "d2"})
        d2.text = str(float(node.get("degree_centrality", 0.0)))

    for idx, edge in enumerate(graph.get("edges", [])):
        e_el = ET.SubElement(
            g_el,
            f"{{{ns}}}edge",
            {"id": f"e{idx}", "source": str(edge["source"]), "target": str(edge["target"])},
        )
        d3 = ET.SubElement(e_el, f"{{{ns}}}data", {"key": "d3"})
        d3.text = str(int(edge.get("count", 1)))
        d4 = ET.SubElement(e_el, f"{{{ns}}}data", {"key": "d4"})
        d4.text = str(float(edge.get("mean_latency_s", 0.0)))
        d5 = ET.SubElement(e_el, f"{{{ns}}}data", {"key": "d5"})
        d5.text = str(int(edge.get("vocal_copies", 0)))

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return xml_bytes.decode("utf-8")
