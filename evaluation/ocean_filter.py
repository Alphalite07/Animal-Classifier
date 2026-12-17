"""Ocean-Basin & Seasonal Geographic Prior Filter (DELPHINUS v1.2.0).

Marine bioacoustics equivalent of BirdNET's GPS + week species list filter.
Loads the curated IUCN/OBIS/NOAA species-basin registry in
`data/cetacean_basins.json`, resolves an ocean basin by name or `(lat, lon)`,
and applies soft prior weighting or hard masking to multi-species class
probabilities while always preserving the unfiltered `raw_probs` view.
"""
from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_REGISTRY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "cetacean_basins.json",
)

# Generic vocalization/noise classes (non-species) pass through unfiltered
GENERIC_CLASSES = {
    "whistle",
    "click",
    "burst_pulse",
    "ambient_noise",
    "ocean_noise",
    "noise",
}


class OceanBasinFilter:
    """Geographic and seasonal cetacean species prior filter."""

    def __init__(self, registry_path: str = DEFAULT_REGISTRY_PATH) -> None:
        self.registry_path = registry_path
        with open(registry_path, encoding="utf-8") as fh:
            self._data: dict[str, Any] = json.load(fh)
        self._basins: dict[str, dict[str, Any]] = self._data["basins"]
        self._species_meta: dict[str, dict[str, Any]] = self._data["species"]
        # Build canonical alias -> scientific name lookup
        self._alias_map: dict[str, str] = {}
        for sci, meta in self._species_meta.items():
            self._alias_map[sci.lower()] = sci
            self._alias_map[sci.lower().replace(" ", "_")] = sci
            self._alias_map[meta["common_name"].lower()] = sci
            for alias in meta.get("aliases", []):
                self._alias_map[alias.lower()] = sci

    def list_basins(self) -> list[dict[str, Any]]:
        out = []
        for bid, b in sorted(self._basins.items()):
            out.append({
                "id": bid,
                "name": b["name"],
                "n_species": len(b["species"]),
                "species": sorted(b["species"].keys()),
            })
        return out

    def canonical_species(self, label: str) -> str | None:
        return self._alias_map.get(str(label or "").strip().lower())

    def resolve_basin(
        self,
        basin: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> dict[str, Any]:
        """Resolve basin by explicit ID or `(lat, lon)` coordinate."""
        if basin:
            key = basin.strip().lower()
            if key not in self._basins:
                valid = ", ".join(sorted(self._basins.keys()))
                raise ValueError(f"Unknown ocean basin {basin!r}. Valid basins: {valid}")
            return {"id": key, **self._basins[key]}

        if lat is None or lon is None:
            raise ValueError("Provide either `basin` or both `lat` and `lon`")
        if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
            raise ValueError(f"Coordinates out of range: lat={lat}, lon={lon}")

        # Check basins in priority order (more specific seas like Mediterranean first)
        ordered = sorted(self._basins.items(), key=lambda kv: (kv[1].get("priority", 99), kv[0]))
        for bid, b in ordered:
            for lat_min, lat_max, lon_min, lon_max in b.get("bounds", []):
                if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                    return {"id": bid, **b}
        raise ValueError(f"No ocean basin matched coordinates ({lat}, {lon})")

    def species_priors(
        self,
        *,
        basin: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
        month: int | None = None,
        mode: str = "soft",
        out_of_range_weight: float = 0.05,
        off_season_weight: float = 0.35,
    ) -> dict[str, Any]:
        """Compute per-species presence priors for a basin (and optional month 1-12)."""
        if month is not None and not (1 <= int(month) <= 12):
            raise ValueError(f"month must be in 1..12 (got {month})")
        if mode not in ("soft", "hard"):
            raise ValueError(f"mode must be 'soft' or 'hard' (got {mode!r})")

        resolved = self.resolve_basin(basin=basin, lat=lat, lon=lon)
        sp_table = resolved["species"]
        priors: dict[str, float] = {}
        expected: list[str] = []
        seasonal_off: list[str] = []
        out_of_range: list[str] = []

        for sci in sorted(self._species_meta.keys()):
            entry = sp_table.get(sci)
            if entry is None:
                priors[sci] = 0.0 if mode == "hard" else float(out_of_range_weight)
                out_of_range.append(sci)
            else:
                months = entry.get("months", list(range(1, 13)))
                if month is None or int(month) in months:
                    priors[sci] = 1.0
                    expected.append(sci)
                else:
                    priors[sci] = 0.0 if mode == "hard" else float(off_season_weight)
                    seasonal_off.append(sci)

        return {
            "basin_id": resolved["id"],
            "basin_name": resolved["name"],
            "month": int(month) if month is not None else None,
            "mode": mode,
            "priors": priors,
            "expected_species": expected,
            "off_season_species": seasonal_off,
            "out_of_range_species": out_of_range,
        }

    def filter_probabilities(
        self,
        probs: dict[str, float],
        *,
        basin: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
        month: int | None = None,
        mode: str = "soft",
        out_of_range_weight: float = 0.05,
        off_season_weight: float = 0.35,
    ) -> dict[str, Any]:
        """Apply geographic/seasonal priors to class probabilities and renormalize.

        Always preserves `raw_probs` unchanged so researchers can inspect
        out-of-range detections/anomalies.
        """
        prior_info = self.species_priors(
            basin=basin,
            lat=lat,
            lon=lon,
            month=month,
            mode=mode,
            out_of_range_weight=out_of_range_weight,
            off_season_weight=off_season_weight,
        )
        priors = prior_info["priors"]
        raw = {str(k): float(v) for k, v in probs.items()}

        weighted: dict[str, float] = {}
        flagged_out_of_range: list[str] = []
        for label, p in raw.items():
            if label.lower() in GENERIC_CLASSES:
                w = 1.0
            else:
                sci = self.canonical_species(label)
                if sci is None:
                    w = 1.0
                else:
                    w = priors.get(sci, 1.0)
                    if sci in prior_info["out_of_range_species"]:
                        flagged_out_of_range.append(label)
            weighted[label] = max(0.0, p) * w

        total = sum(weighted.values())
        if total > 0:
            filtered = {k: round(v / total, 6) for k, v in weighted.items()}
        else:
            # If hard masking zeroed every class, keep raw_probs intact and note fallback
            filtered = dict(raw)

        top_label = max(filtered, key=filtered.get) if filtered else None
        return {
            "basin_id": prior_info["basin_id"],
            "basin_name": prior_info["basin_name"],
            "month": prior_info["month"],
            "mode": mode,
            "top_label": top_label,
            "top_prob": filtered.get(top_label, 0.0) if top_label else 0.0,
            "filtered_probs": filtered,
            "raw_probs": raw,
            "flagged_out_of_range": flagged_out_of_range,
            "expected_species": prior_info["expected_species"],
        }
