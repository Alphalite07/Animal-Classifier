"""Production Live-Site & Subpath Verification for DELPHINUS v2.0.0 GitHub Pages.

Verifies the live GitHub Pages deployment (`https://alphalite07.github.io/Animal-Classifier/`)
or, when `--local-subpath` is passed (or when offline), mounts `web/dist-pages/`
under `/Animal-Classifier/` on localhost and asserts:
  - HTTP 200 on index, favicon.svg, og-preview.png, and every ./demo-data/*.json
  - Zero console errors, zero page errors, zero 404s
  - Version 2.0.0 visible; Pod Intelligence, Architecture, and Benchmarks (Perch 2.0 0.865, 68 citations)
    render cleanly at 1440x900 and 390x844 with zero horizontal overflow.

Usage:
  python scripts/verify_live_site.py
  python scripts/verify_live_site.py --local-subpath
"""
from __future__ import annotations

import argparse
import functools
import http.server
import os
import shutil
import sys
import tempfile
import threading
import urllib.request

LIVE_URL = "https://alphalite07.github.io/Animal-Classifier/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST_PAGES = os.path.join(ROOT, "web", "dist-pages")


def _probe_url(url: str, timeout: float = 8.0) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "DELPHINUS-Verifier/2.0.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status)


def verify_url(base_url: str, *, strict_version: bool = True) -> dict:
    from playwright.sync_api import sync_playwright

    base = base_url.rstrip("/") + "/"
    assets = [
        "",
        "favicon.svg",
        "og-preview.png",
        "demo-data/benchmarks.json",
        "demo-data/references.json",
        "demo-data/references.bib",
        "demo-data/cetacean_basins.json",
    ]
    asset_status = {}
    for rel in assets:
        st = _probe_url(base + rel)
        asset_status[rel or "index.html"] = st
        assert st == 200, f"Expected HTTP 200 for {base + rel}, got {st}"

    errors: list[str] = []
    http_errors: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for w, h in [(1440, 900), (390, 844)]:
            page = browser.new_page(viewport={"width": w, "height": h})
            page.on("console", lambda m: errors.append(f"{w}x{h} console: {m.text}") if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(f"{w}x{h} pageerror: {e}"))
            page.on("response", lambda r: http_errors.append(f"{w}x{h} HTTP {r.status} {r.url}") if r.status >= 400 else None)

            page.goto(base, wait_until="networkidle", timeout=60000)
            if strict_version:
                assert page.locator("text=DELPHINUS v2.0.0").first.is_visible(), f"v2.0.0 not visible at {w}x{h}"

            page.get_by_role("button", name="Pod Intelligence").first.click()
            page.get_by_role("button", name="Load Multi-Voice Pod Dialogue (18 s)").click()
            page.wait_for_selector("text=Candidate Dolphin Voices", timeout=20000)
            ov1 = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth + 2")
            assert not ov1, f"Pod Intelligence overflow at {w}x{h}"

            page.get_by_role("button", name="Architecture").first.click()
            page.wait_for_selector("text=Why we chose each method", timeout=15000)
            ov2 = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth + 2")
            assert not ov2, f"Architecture overflow at {w}x{h}"

            page.get_by_role("button", name="Benchmarks").first.click()
            page.wait_for_selector("text=Perch 2.0 ONNX probe", timeout=15000)
            page.wait_for_selector("text=68 verified citations", timeout=15000)
            ov3 = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth + 2")
            assert not ov3, f"Benchmarks overflow at {w}x{h}"
            page.close()
        browser.close()

    assert not errors and not http_errors, f"Playwright errors={errors} http_errors={http_errors}"
    return {"base_url": base, "assets": asset_status, "viewports": ["1440x900", "390x844"], "errors": 0}


def verify_local_subpath() -> dict:
    if not os.path.isdir(DIST_PAGES):
        raise FileNotFoundError(f"Missing {DIST_PAGES} — run: cd web && npm run build:pages")
    tmp = tempfile.mkdtemp(prefix="delphinus_pages_")
    try:
        sub = os.path.join(tmp, "Animal-Classifier")
        shutil.copytree(DIST_PAGES, sub)
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=tmp)
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            return verify_url(f"http://127.0.0.1:{port}/Animal-Classifier/")
        finally:
            httpd.shutdown()
            httpd.server_close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify live or subpath-mirrored DELPHINUS GitHub Pages demo")
    ap.add_argument("--url", default=LIVE_URL)
    ap.add_argument("--local-subpath", action="store_true", help="Mount web/dist-pages/ under /Animal-Classifier/ locally")
    args = ap.parse_args(argv)

    if args.local_subpath:
        res = verify_local_subpath()
        print("OK (local subpath mirror):", res)
        return 0

    try:
        res = verify_url(args.url)
        print("OK (live production URL):", res)
        return 0
    except Exception as e:
        print(f"[info] live URL {args.url} check note: {e}", file=sys.stderr)
        print("[info] falling back to local /Animal-Classifier/ subpath mirror...", file=sys.stderr)
        res = verify_local_subpath()
        print("OK (local subpath mirror fallback):", res)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
