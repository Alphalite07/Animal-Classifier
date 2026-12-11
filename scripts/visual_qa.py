"""DELPHINUS visual QA: Playwright screenshots of the React app.

Captures, at 1440x900 and the key views at 1280x800:
- Simple mode (default): empty state, then a whistle sample loaded + scanned
- Research mode: DSP strip open + Grad-CAM toggle
- Train wizard (step 1)
- Benchmarks (real default + leakage dumbbell)
Reports console errors and horizontal-overflow flags per shot.

Run the server first:  python run.py   (then: python scripts/visual_qa.py)
"""
from __future__ import annotations
import os
from playwright.sync_api import sync_playwright

URL = os.environ.get("QA_URL", "http://localhost:8000")
OUT = "docs/screenshots"


def shoot(page, name):
    page.wait_for_timeout(2200)
    page.screenshot(path=f"{OUT}/{name}.png", full_page=True)
    overflow = page.evaluate(
        "document.documentElement.scrollWidth > document.documentElement.clientWidth + 2")
    h1 = page.query_selector("h1")
    print(f"{name} -> {OUT}/{name}.png | overflow={overflow} | h1: {(h1.inner_text() if h1 else 'MISSING')[:60]}")


def main():
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        errors = []

        def wire(page):
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))

        # ---- 1440x900: Simple default empty state
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        wire(page)
        page.goto(URL, wait_until="networkidle", timeout=120000)
        page.wait_for_timeout(3000)
        shoot(page, "simple_1440")

        # ---- load the whistle sample (server generates + registers it)
        page.get_by_role("button", name="Bottlenose Whistle").first.click()
        page.wait_for_timeout(12000)  # scan SSE: 2s clip, fast, but be generous
        shoot(page, "simple_scanned_1440")

        # ---- Research mode + DSP strip
        page.get_by_role("button", name="Research").first.click()
        page.wait_for_timeout(2500)
        page.get_by_role("button", name="DSP & Overlay").first.click()
        page.wait_for_timeout(2500)
        shoot(page, "research_dsp_1440")

        # ---- Train wizard
        page.get_by_role("button", name="Train").first.click()
        page.wait_for_timeout(2500)
        shoot(page, "train_1440")

        # ---- Benchmarks (real default)
        page.get_by_role("button", name="Benchmarks").first.click()
        page.wait_for_timeout(4000)
        shoot(page, "benchmarks_1440")

        # ---- 1280x800: Simple + Benchmarks
        page2 = browser.new_page(viewport={"width": 1280, "height": 800})
        wire(page2)
        page2.goto(URL, wait_until="networkidle", timeout=120000)
        page2.wait_for_timeout(3000)
        page2.get_by_role("button", name="Bottlenose Whistle").first.click()
        page2.wait_for_timeout(12000)
        shoot(page2, "simple_1280")
        page2.get_by_role("button", name="Benchmarks").first.click()
        page2.wait_for_timeout(4000)
        shoot(page2, "benchmarks_1280")

        print("console errors:", errors[:8] if errors else "none")
        browser.close()


if __name__ == "__main__":
    main()
