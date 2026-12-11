"""Headless visual QA: render all 5 Streamlit sections with Playwright,
screenshot each, and report console errors + basic layout metrics."""
from __future__ import annotations
import os
from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
OUT = "docs/screenshots"
SECTIONS = ["Overview", "Acoustic Analysis", "Model Evaluation", "Dataset Explorer", "System"]


def main():
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(URL, wait_until="networkidle", timeout=120000)
        page.wait_for_timeout(4000)
        for sec in SECTIONS:
            page.get_by_text(sec, exact=True).first.click()
            page.wait_for_timeout(3500)
            name = sec.lower().replace(" ", "_")
            page.screenshot(path=f"{OUT}/{name}.png", full_page=True)
            title = page.query_selector("h1")
            print(sec, "->", f"{OUT}/{name}.png", "| h1:", title.inner_text() if title else "MISSING")
        print("console errors:", errors[:5] if errors else "none")
        browser.close()


if __name__ == "__main__":
    main()
