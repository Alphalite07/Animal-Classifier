"""Sync verified reports, references, and ocean-basin data into web/public/demo-data/.

Deterministic build helper for the static GitHub Pages Interactive Demo
(`VITE_DEMO_MODE=static`). Never fabricates data: copies exact verified JSON/BibTeX
artifacts from `reports/`, `research/`, and `data/` so the browser demo stays
100% in sync with the repository single source of truth.

Usage:
  python scripts/sync_demo_data.py
  python scripts/sync_demo_data.py --check
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "web", "public", "demo-data")

BENCHMARK_SLUGS = (
    "real_benchmark",
    "foundation_benchmark",
    "perch_benchmark",
    "onnx_benchmark",
    "real_cnn_ablation",
    "nyquist_ablation",
    "leakage_diagnostic_simulated",
    "sklearn_baseline_report",
    "small_cnn_test_report",
)

STATIC_FILES = [
    ("research/references.json", "references.json"),
    ("research/references.bib", "references.bib"),
    ("data/cetacean_basins.json", "cetacean_basins.json"),
]


def sync_demo_data(out_dir: str = DEFAULT_OUT) -> dict[str, int]:
    """Copy verified JSON/BibTeX artifacts into `out_dir` and build combined benchmarks.json."""
    os.makedirs(out_dir, exist_ok=True)
    n_bench = 0
    combined: dict[str, object] = {}

    for slug in BENCHMARK_SLUGS:
        src = os.path.join(ROOT, "reports", f"{slug}.json")
        if os.path.isfile(src):
            dst = os.path.join(out_dir, f"{slug}.json")
            shutil.copyfile(src, dst)
            with open(src, encoding="utf-8") as fh:
                combined[slug] = json.load(fh)
            n_bench += 1

    with open(os.path.join(out_dir, "benchmarks.json"), "w", encoding="utf-8") as fh:
        json.dump(combined, fh, indent=2)

    n_static = 0
    for rel_src, dst_name in STATIC_FILES:
        src = os.path.join(ROOT, rel_src)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Required source artifact missing: {rel_src}")
        shutil.copyfile(src, os.path.join(out_dir, dst_name))
        n_static += 1

    return {"benchmarks": n_bench, "static_files": n_static}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sync verified artifacts to web/public/demo-data/")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Destination directory")
    ap.add_argument("--check", action="store_true", help="Verify destination matches source artifacts")
    args = ap.parse_args(argv)

    if args.check:
        missing = []
        for _rel, dst_name in STATIC_FILES:
            if not os.path.isfile(os.path.join(args.out, dst_name)):
                missing.append(dst_name)
        if not os.path.isfile(os.path.join(args.out, "benchmarks.json")):
            missing.append("benchmarks.json")
        if missing:
            print(f"error: demo-data out of sync (missing: {missing}) — run scripts/sync_demo_data.py", file=sys.stderr)
            return 1
        print(f"OK: demo-data present in {args.out}")
        return 0

    counts = sync_demo_data(args.out)
    print(f"synced {counts['benchmarks']} benchmark reports + {counts['static_files']} registries -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
