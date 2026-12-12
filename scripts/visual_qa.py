"""DELPHINUS visual QA: Playwright screenshots + error audit of the React app.

Flow (v1.0.0 full-timeline workbench):
- 1440x900: Simple default empty state; load a 10-minute file with planted
  whistles via Open Large Local File; wait for scan; shoot Fit-All overview;
  click Play (streaming playback from 0:00) and shoot; jump via minimap
  brush to ~4:30, zoom presets 15s/4s and shoot detail; flip
  Simple<->Research (state must persist) and shoot DSP strip; Train wizard;
  Benchmarks.
- 1280x800: same file, mode-flip preservation, zoom 1m.
- 1024x768: responsive pass (Fit All + zoom).
Asserts: zero console errors, zero page errors, zero 4xx/5xx responses,
zero horizontal overflow. Screenshots saved to docs/screenshots/.

Run:  python run.py            (in another terminal)
      python scripts/visual_qa.py
Generate the QA file first if needed: python scripts/make_qa_file.py
"""
from __future__ import annotations
import os, sys
from playwright.sync_api import sync_playwright

URL = os.environ.get("QA_URL", "http://localhost:8000")
OUT = "docs/screenshots"
QA_WAV = os.path.abspath(os.environ.get(
    "QA_WAV", os.path.join("docs", "qa_ten_minutes.wav")))


def make_qa_file(path: str) -> None:
    """10-min mono @22.05kHz: quiet noise + whistles at 0:05 / 4:30 / 9:45."""
    import numpy as np
    import soundfile as sf
    sr, dur = 22050, 600.0
    starts = [5.0, 270.0, 585.0]
    rng = np.random.default_rng(7)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with sf.SoundFile(path, "w", samplerate=sr, channels=1, subtype="PCM_16") as f:
        t_end = 0.0
        while t_end < dur:
            n = int(min(10.0, dur - t_end) * sr)
            t = (np.arange(n) + int(t_end * sr)) / sr
            y = 0.02 * rng.standard_normal(n).astype(np.float32)
            for s in starts:
                if t_end <= s < t_end + 10.0:
                    m = (t >= s) & (t < s + 0.6)
                    y[m] += (0.7 * np.sin(2 * np.pi * 8000.0 * t[m])).astype(np.float32)
            f.write(y)
            t_end += n / sr


def shoot(page, name, errors):
    page.wait_for_timeout(2500)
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
        if r.status >= 400:
            http_errors.append(f"{r.status} {r.url}")
    page.on("response", on_response)


def load_long_file(page):
    page.get_by_placeholder("Big file already on this computer? Paste its path…").fill(QA_WAV)
    page.get_by_role("button", name="Open Large Local File").click()
    # scan of 10 min: wait until the done state text appears
    page.wait_for_selector("text=dolphin sound", timeout=240000)
    page.wait_for_timeout(3000)
    page.wait_for_selector("text=Whole recording summary", timeout=60000)


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(QA_WAV):
        print(f"generating QA file {QA_WAV} ...")
        make_qa_file(QA_WAV)

    errors, http_errors = [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()

        # ---------------- 1440x900 ----------------
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        wire(page, errors, http_errors)
        page.goto(URL, wait_until="networkidle", timeout=120000)
        page.wait_for_timeout(3000)
        shoot(page, "simple_empty_1440", errors)

        load_long_file(page)
        shoot(page, "simple_fitall_1440", errors)

        # streaming playback from the start
        page.get_by_role("button", name="Play").click()
        page.wait_for_timeout(3500)
        shoot(page, "simple_playing_1440", errors)
        page.get_by_role("button", name="Pause").click()
        page.wait_for_timeout(800)

        # jump via minimap brush to ~4:30 (click at 45% of the track width)
        box = page.locator("canvas").nth(0).bounding_box()
        if box:
            page.mouse.click(box["x"] + box["width"] * 0.45, box["y"] + box["height"] / 2)
            page.wait_for_timeout(1500)
        page.get_by_role("button", name="15s", exact=True).click()
        page.wait_for_timeout(2000)
        shoot(page, "simple_detail_15s_1440", errors)
        page.get_by_role("button", name="4s", exact=True).click()
        page.wait_for_timeout(2000)
        shoot(page, "simple_detail_4s_1440", errors)

        # mode flip must preserve file/view/playhead
        page.get_by_role("button", name="Research").first.click()
        page.wait_for_timeout(2000)
        page.get_by_role("button", name="DSP & Overlay").click()
        page.wait_for_timeout(2000)
        shoot(page, "research_dsp_1440", errors)
        page.keyboard.press("0")  # fit all in research too
        page.wait_for_timeout(1500)
        shoot(page, "research_fitall_1440", errors)

        # Train wizard step 1 + Benchmarks
        page.get_by_role("button", name="Train").first.click()
        page.wait_for_timeout(2000)
        shoot(page, "train_1440", errors)
        page.get_by_role("button", name="Benchmarks").first.click()
        page.wait_for_timeout(4000)
        shoot(page, "benchmarks_1440", errors)
        page.close()

        # ---------------- 1280x800 ----------------
        page2 = browser.new_page(viewport={"width": 1280, "height": 800})
        wire(page2, errors, http_errors)
        page2.goto(URL, wait_until="networkidle", timeout=120000)
        page2.wait_for_timeout(3000)
        load_long_file(page2)
        page2.get_by_role("button", name="1m", exact=True).click()
        page2.wait_for_timeout(2000)
        shoot(page2, "simple_1m_1280", errors)
        page2.get_by_role("button", name="Research").first.click()
        page2.wait_for_timeout(2000)
        shoot(page2, "research_1280", errors)
        page2.close()

        # ---------------- 1024x768 ----------------
        page3 = browser.new_page(viewport={"width": 1024, "height": 768})
        wire(page3, errors, http_errors)
        page3.goto(URL, wait_until="networkidle", timeout=120000)
        page3.wait_for_timeout(3000)
        load_long_file(page3)
        shoot(page3, "simple_fitall_1024", errors)
        page3.get_by_role("button", name="15s", exact=True).click()
        page3.wait_for_timeout(2000)
        shoot(page3, "simple_15s_1024", errors)
        page3.close()

        browser.close()

    print(f"console/page errors: {errors[:10] if errors else 'none'}")
    print(f"HTTP 4xx/5xx: {http_errors[:10] if http_errors else 'none'}")
    bad = bool(errors or http_errors)
    print("QA FAILED" if bad else "QA PASSED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
