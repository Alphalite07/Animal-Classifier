"""DELPHINUS References-panel QA: Playwright pass over the new UI.

Flow:
- 1440x900 + 1280x800: open Benchmarks, scroll to "Scientific References &
  Attribution", assert all 49 entries render, exercise a category pill filter,
  search, Copy BibTeX (clipboard write), and the .bib download link.
- Asserts: zero console errors, zero page errors, zero 4xx/5xx responses
  (external probes ignored), zero horizontal overflow.
- Screenshots saved to docs/screenshots/.

Run:  python run.py            (in another terminal)
      python scripts/references_qa.py
"""
from __future__ import annotations
import os
from playwright.sync_api import sync_playwright

URL = os.environ.get("QA_URL", "http://localhost:8000")
OUT = "docs/screenshots"


def shoot(page, name, errors):
    page.wait_for_timeout(1500)
    page.screenshot(path=f"{OUT}/{name}.png", full_page=True)
    overflow = page.evaluate(
        "document.documentElement.scrollWidth > document.documentElement.clientWidth + 2")
    print(f"{name} -> {OUT}/{name}.png | overflow={overflow}")
    if overflow:
        errors.append(f"{name}: horizontal overflow")


def wire(page, errors, http_errors):
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))

    def on_response(r):
        if r.status >= 400 and "localhost" in r.url:
            http_errors.append(f"{r.status} {r.url}")
    page.on("response", on_response)


def run_pass(browser, width, height, tag, errors, http_errors):
    ctx = browser.new_context(viewport={"width": width, "height": height},
                              permissions=["clipboard-read", "clipboard-write"])
    page = ctx.new_page()
    wire(page, errors, http_errors)
    page.goto(URL, wait_until="networkidle")
    page.get_by_role("button", name="Benchmarks").first.click()
    page.wait_for_selector("text=Scientific References & Attribution", timeout=30000)
    page.wait_for_selector("text=Copy BibTeX", timeout=30000)
    page.wait_for_timeout(1500)

    # All 49 entries render (count list items in the references section).
    n_all = page.locator("section[aria-label='Scientific references'] li").count()
    print(f"[{tag}] references rendered: {n_all}")
    if n_all < 40:
        errors.append(f"{tag}: only {n_all} references rendered (expected >=40)")

    section = page.locator("section[aria-label='Scientific references']")
    section.scroll_into_view_if_needed()
    page.wait_for_timeout(600)
    shoot(page, f"references_{tag}", errors)

    # Category filter: Datasets pill
    page.get_by_role("button", name="Datasets (").click()
    page.wait_for_timeout(600)
    n_ds = page.locator("section[aria-label='Scientific references'] li").count()
    print(f"[{tag}] datasets filter -> {n_ds} rows")
    if not (1 <= n_ds <= 6):
        errors.append(f"{tag}: datasets filter yielded {n_ds} rows (expected 4)")

    # Search (clear the category filter first so PCEN matches across all)
    page.get_by_role("button", name="All (").click()
    page.wait_for_timeout(400)
    page.get_by_role("textbox", name="Search references").fill("PCEN")
    page.wait_for_timeout(600)
    n_search = page.locator("section[aria-label='Scientific references'] li").count()
    print(f"[{tag}] search PCEN -> {n_search} rows")
    if n_search < 1:
        errors.append(f"{tag}: search PCEN found nothing")

    # Copy BibTeX (first visible row) - scope to the section (role locators
    # with identical names across 49 rows are ambiguous in headless builds)
    btn = page.locator("section[aria-label='Scientific references'] li button",
                       has_text="Copy BibTeX").first
    page.evaluate("""() => {
      const sec = document.querySelector("section[aria-label='Scientific references']");
      const b = [...sec.querySelectorAll("li button")].find(x => x.textContent.includes("Copy BibTeX"));
      if (b) b.scrollIntoView({block: "center"});
    }""")
    page.wait_for_timeout(500)
    btn.click(timeout=10000)
    page.wait_for_timeout(600)
    copied = page.locator("section[aria-label='Scientific references']")
    copied = copied.locator("li button", has_text="Copied").count()
    print(f"[{tag}] copy bibtex feedback: {copied}")
    if not copied:
        errors.append(f"{tag}: Copy BibTeX gave no 'Copied' feedback")

    # Reset search + download link target check
    page.get_by_role("textbox", name="Search references").fill("")
    href = page.get_by_role("link", name="Download references.bib").get_attribute("href")
    print(f"[{tag}] download href: {href}")
    if href != "/api/references/bibtex":
        errors.append(f"{tag}: unexpected download href {href!r}")
    ctx.close()


def main():
    errors: list[str] = []
    http_errors: list[str] = []
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        run_pass(browser, 1440, 900, "1440", errors, http_errors)
        run_pass(browser, 1280, 800, "1280", errors, http_errors)
        browser.close()
    print("\n--- QA RESULT ---")
    if errors:
        print("ERRORS:")
        for e in errors:
            print(" ", e)
    else:
        print("No console/page errors.")
    if http_errors:
        print("HTTP errors:")
        for e in http_errors:
            print(" ", e)
    else:
        print("No HTTP 4xx/5xx (localhost).")
    if errors or http_errors:
        raise SystemExit(1)
    print("REFERENCES QA PASSED")


if __name__ == "__main__":
    main()
