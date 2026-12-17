"""Persistent Pod Voice Catalog (DELPHINUS v2.0.0).

Stores named dolphin signature whistle templates in gitignored `data/pod_catalog/`
so researchers can name discovered voices (`Voice_A` -> `"Nautilus"`) and
automatically recognize returning individuals across future recordings.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Sequence

import numpy as np

from social.sigid import contour_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CATALOG_DIR = os.path.join(ROOT, "data", "pod_catalog")


class PodCatalog:
    """JSON-backed persistent signature-whistle template store."""

    def __init__(self, catalog_dir: str = DEFAULT_CATALOG_DIR) -> None:
        self.catalog_dir = catalog_dir
        self.catalog_path = os.path.join(catalog_dir, "catalog.json")
        os.makedirs(self.catalog_dir, exist_ok=True)

    def _load(self) -> list[dict[str, Any]]:
        if not os.path.isfile(self.catalog_path):
            return []
        try:
            with open(self.catalog_path, encoding="utf-8") as fh:
                data = json.load(fh)
            return list(data.get("voices", [])) if isinstance(data, dict) else []
        except Exception:
            return []

    def _save(self, voices: list[dict[str, Any]]) -> None:
        os.makedirs(self.catalog_dir, exist_ok=True)
        with open(self.catalog_path, "w", encoding="utf-8") as fh:
            json.dump({"version": "2.0.0", "voices": voices}, fh, indent=2)

    def list_voices(self) -> list[dict[str, Any]]:
        return self._load()

    def save_voice(
        self,
        name: str,
        template_contour: Sequence[float],
        *,
        notes: str = "",
        source_audio: str = "",
        voice_id: str | None = None,
    ) -> dict[str, Any]:
        clean_name = str(name or "").strip()[:80]
        if not clean_name:
            raise ValueError("Voice name must be non-empty")
        arr = [round(float(v), 5) for v in template_contour]
        if not arr:
            raise ValueError("template_contour must be non-empty")

        voices = self._load()
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rec = {
            "id": voice_id or uuid.uuid4().hex[:10],
            "name": clean_name,
            "template_contour": arr,
            "notes": str(notes or "")[:300],
            "source_audio": str(source_audio or "")[:160],
            "updated_at": now,
        }
        # Upsert by id or name
        replaced = False
        for i, existing in enumerate(voices):
            if existing.get("id") == rec["id"] or existing.get("name", "").lower() == clean_name.lower():
                rec["id"] = existing.get("id", rec["id"])
                voices[i] = rec
                replaced = True
                break
        if not replaced:
            voices.append(rec)
        self._save(voices)
        return rec

    def match_contour(self, contour: Sequence[float], *, min_sim: float = 0.78) -> dict[str, Any] | None:
        voices = self._load()
        if not voices:
            return None
        query = np.asarray(contour, dtype=np.float32)
        best: dict[str, Any] | None = None
        best_sim = 0.0
        for v in voices:
            tmpl = np.asarray(v.get("template_contour", []), dtype=np.float32)
            if len(tmpl) == 0:
                continue
            sim = contour_similarity(query, tmpl)
            if sim >= min_sim and sim > best_sim:
                best_sim = sim
                best = {"id": v["id"], "name": v["name"], "similarity": round(float(sim), 4)}
        return best

    def delete_voice(self, voice_id: str) -> bool:
        voices = self._load()
        kept = [v for v in voices if v.get("id") != voice_id]
        if len(kept) == len(voices):
            return False
        self._save(kept)
        return True
