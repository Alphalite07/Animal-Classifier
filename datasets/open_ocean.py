"""Public Open-Ocean AWS S3 Hydrophone Connector (DELPHINUS v2.0.0).

Zero-`boto3` client using standard HTTP + AWS S3 Open Data XML listings and
byte-range fetches for curated public marine bioacoustics archives:
  - Orcasound (`audio-orcasound-net` — Salish Sea public hydrophone archive)
  - MBARI MARS (`pacific-sound-256khz-2024` / Monterey Bay 891 m seafloor)
  - NOAA NCEI Passive Acoustic Archive (`noaa-passive-bioacoustic`)

Enforces a strict SSRF hostname allowlist — arbitrary non-whitelisted URLs
are rejected before any network call is attempted.
"""
from __future__ import annotations

import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

STATIONS: dict[str, dict[str, Any]] = {
    "orcasound": {
        "id": "orcasound",
        "name": "Orcasound — Salish Sea Hydrophone Network",
        "region": "North Pacific (Salish Sea, WA, USA)",
        "bucket": "audio-orcasound-net",
        "base_url": "https://audio-orcasound-net.s3.amazonaws.com",
        "default_prefix": "rpi_orcasound_lab/",
        "sample_rate_hz": 48000,
        "license": "CC BY-NC-SA 4.0 (Orcasound Open Data)",
        "docs_url": "https://registry.opendata.aws/orcasound/",
    },
    "mbari_mars": {
        "id": "mbari_mars",
        "name": "MBARI MARS — Monterey Bay 891 m Seafloor Observatory",
        "region": "Eastern North Pacific (Monterey Bay, CA, USA)",
        "bucket": "pacific-sound-256khz-2024",
        "base_url": "https://pacific-sound-256khz-2024.s3.amazonaws.com",
        "default_prefix": "",
        "sample_rate_hz": 256000,
        "license": "CC BY 4.0 (MBARI Pacific Ocean Sound Recordings)",
        "docs_url": "https://registry.opendata.aws/pacific-sound/",
    },
    "noaa_ncei": {
        "id": "noaa_ncei",
        "name": "NOAA NCEI Passive Acoustic Data Archive",
        "region": "Multi-Basin (Atlantic, Pacific, Gulf of Mexico)",
        "bucket": "noaa-passive-bioacoustic",
        "base_url": "https://noaa-passive-bioacoustic.s3.amazonaws.com",
        "default_prefix": "",
        "sample_rate_hz": 96000,
        "license": "Public Domain (NOAA NCEI Open Data)",
        "docs_url": "https://registry.opendata.aws/noaa-passive-bioacoustic/",
    },
}

ALLOWED_HOSTS = {
    "audio-orcasound-net.s3.amazonaws.com",
    "pacific-sound-256khz-2024.s3.amazonaws.com",
    "pacific-sound-16khz.s3.amazonaws.com",
    "noaa-passive-bioacoustic.s3.amazonaws.com",
    "s3.amazonaws.com",
    "s3.us-west-2.amazonaws.com",
    "s3.us-east-1.amazonaws.com",
}

AUDIO_EXTS = (".wav", ".flac", ".ts", ".ogg")


def validate_open_ocean_url(url: str) -> str:
    """Strict SSRF allowlist: only permit HTTPS requests to whitelisted open-ocean S3 hosts."""
    parsed = urllib.parse.urlparse(str(url or "").strip())
    if parsed.scheme != "https":
        raise PermissionError(f"Only HTTPS open-ocean URLs are permitted (got scheme {parsed.scheme!r})")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise PermissionError(
            f"Host {host!r} is not in the DELPHINUS Open-Ocean S3 allowlist: {sorted(ALLOWED_HOSTS)}"
        )
    return parsed.geturl()


def list_stations() -> list[dict[str, Any]]:
    return [dict(v) for v in STATIONS.values()]


def parse_s3_list_xml(xml_text: str, base_url: str, *, audio_only: bool = True) -> list[dict[str, Any]]:
    """Parse standard AWS S3 ListObjectsV2 XML into recording metadata rows."""
    root = ET.fromstring(xml_text)
    # Strip XML namespace if present
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    rows: list[dict[str, Any]] = []
    for item in root.findall(f"{ns}Contents"):
        key_el = item.find(f"{ns}Key")
        size_el = item.find(f"{ns}Size")
        mod_el = item.find(f"{ns}LastModified")
        if key_el is None or not key_el.text:
            continue
        key = key_el.text.strip()
        if audio_only and not key.lower().endswith(AUDIO_EXTS):
            continue
        size = int(size_el.text) if (size_el is not None and size_el.text) else 0
        url = f"{base_url.rstrip('/')}/{urllib.parse.quote(key, safe='/')}"
        rows.append({
            "key": key,
            "name": os.path.basename(key),
            "size_bytes": size,
            "last_modified": mod_el.text if (mod_el is not None and mod_el.text) else None,
            "url": url,
        })
    return rows


def list_recordings(
    station: str,
    *,
    prefix: str | None = None,
    limit: int = 10,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Query public unsigned AWS S3 ListObjectsV2 XML for a curated hydrophone station."""
    st = STATIONS.get(station.strip().lower())
    if st is None:
        raise ValueError(f"Unknown station {station!r}; valid stations: {sorted(STATIONS)}")

    pfx = st["default_prefix"] if prefix is None else prefix
    qs = urllib.parse.urlencode({"list-type": "2", "max-keys": str(max(1, min(100, int(limit) * 4))), "prefix": pfx})
    url = validate_open_ocean_url(f"{st['base_url']}/?{qs}")

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DELPHINUS/2.0.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            xml_text = resp.read().decode("utf-8", errors="replace")
        recs = parse_s3_list_xml(xml_text, st["base_url"], audio_only=True)[:limit]
        return {"station": st, "status": "ok", "recordings": recs, "count": len(recs)}
    except Exception as e:
        return {
            "station": st,
            "status": "offline_or_unreachable",
            "recordings": [],
            "count": 0,
            "note": f"Could not reach {st['base_url']} ({type(e).__name__}: {e}). Network access is required for live S3 listings.",
        }


def fetch_clip(
    url: str,
    out_path: str,
    *,
    max_mb: float = 16.0,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Download a bounded open-ocean audio clip via byte-range HTTPS fetch (SSRF-allowlisted)."""
    safe_url = validate_open_ocean_url(url)
    max_bytes = int(max(0.1, float(max_mb)) * 1024 * 1024)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    req = urllib.request.Request(
        safe_url,
        headers={
            "User-Agent": "DELPHINUS/2.0.0",
            "Range": f"bytes=0-{max_bytes - 1}",
        },
    )
    total = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(out_path, "wb") as fh:
        while total < max_bytes:
            chunk = resp.read(min(256 * 1024, max_bytes - total))
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)

    return {"url": safe_url, "path": os.path.abspath(out_path), "bytes_written": total}
