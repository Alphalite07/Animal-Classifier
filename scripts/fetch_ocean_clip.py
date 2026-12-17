"""CLI helper to browse and fetch public Open-Ocean AWS S3 hydrophone clips (DELPHINUS v2.0.0).

Usage:
  python scripts/fetch_ocean_clip.py --list-stations
  python scripts/fetch_ocean_clip.py --station orcasound --limit 5
  python scripts/fetch_ocean_clip.py --url https://audio-orcasound-net.s3.amazonaws.com/... --out clip.wav --max-mb 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datasets.open_ocean import fetch_clip, list_recordings, list_stations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DELPHINUS Open-Ocean AWS S3 Hydrophone Connector")
    ap.add_argument("--list-stations", action="store_true", help="List curated public hydrophone stations")
    ap.add_argument("--station", default=None, help="Station ID (orcasound | mbari_mars | noaa_ncei)")
    ap.add_argument("--prefix", default=None, help="Optional S3 key prefix")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--url", default=None, help="Direct allowlisted HTTPS URL to fetch")
    ap.add_argument("--out", default="ocean_clip.wav", help="Output file path for --url")
    ap.add_argument("--max-mb", type=float, default=12.0, help="Max megabytes to download")
    args = ap.parse_args(argv)

    if args.list_stations:
        print(json.dumps(list_stations(), indent=2))
        return 0

    if args.station:
        res = list_recordings(args.station, prefix=args.prefix, limit=args.limit)
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "ok" else 1

    if args.url:
        try:
            res = fetch_clip(args.url, args.out, max_mb=args.max_mb)
            print(json.dumps(res, indent=2))
            return 0
        except PermissionError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        except Exception as e:
            print(f"error fetching clip: {e}", file=sys.stderr)
            return 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
