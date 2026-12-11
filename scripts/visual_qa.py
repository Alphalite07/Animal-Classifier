"""Workbench visual QA: Playwright screenshots at desktop + laptop sizes.

Captures Analyze (default, DSP open, events run), Benchmarks (Real +
Synthetic), Library at 1440x900 and the key views at 1280x800.
Reports console errors and horizontal-overflow flags per shot.
"""
from __future__ import annotations
import os
from playwright.sync_api import sync_playwright

URL = os.environ.get("QA_URL", "http://localhost:8501")
OUT = "docs/screenshots"


def shoot(page, name, errors):
    page.wait_for_timeout(2500)
    page.screenshot(path=f"{OUT}/{name}.png", full_page=True)
    overflow = page.evaluate(
        "document.documentElement.scrollWidth > document.documentElement.clientWidth + 2")
    h1 = page.query_selector("h1")
    print(f"{name} -> {OUT}/{name}.png | overflow={overflow} | h1: {h1.inner_text() if h1 else 'MISSING'}")


def main():
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        errors = []

        def wire(page):
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))

        page = browser.new_page(viewport={"width": 1440, "height": 900})
        wire(page)
        page.goto(URL, wait_until="networkidle", timeout=180000)
        page.wait_for_timeout(5000)
        shoot(page, "analyze_1440", errors)

        # DSP expander open
        page.get_by_text("DSP & Overlay", exact=False).first.click()
        page.wait_for_timeout(2500)
        shoot(page, "analyze_dsp_1440", errors)

        # Run the event pass if present
        ev = page.get_by_text("Run sliding-window event pass", exact=False)
        if ev.count():
            ev.first.click()
            page.wait_for_timeout(6000)
            shoot(page, "analyze_events_1440", errors)

        # Benchmarks — Real default
        page.get_by_text("Benchmarks", exact=True).first.click()
        page.wait_for_timeout(4000)
        shoot(page, "benchmarks_real_1440", errors)
        syn = page.get_by_text("Synthetic · Controlled Suite", exact=False)
        if syn.count():
            syn.first.click(); page.wait_for_timeout(3500)
            shoot(page, "benchmarks_synthetic_1440", errors)

        # Library
        page.get_by_text("Library", exact=True).first.click()
        page.wait_for_timeout(3500)
        shoot(page, "library_1440", errors)

        # Laptop size: Analyze + Benchmarks
        page2 = browser.new_page(viewport={"width": 1280, "height": 800})
        wire(page2)
        page2.goto(URL, wait_until="networkidle", timeout=180000)
        page2.wait_for_timeout(5000)
        shoot(page2, "analyze_1280", errors)
        page2.get_by_text("Benchmarks", exact=True).first.click()
        page2.wait_for_timeout(4000)
        shoot(page2, "benchmarks_real_1280", errors)

        print("console errors:", errors[:8] if errors else "none")
        browser.close()


if __name__ == "__main__":
    main()
