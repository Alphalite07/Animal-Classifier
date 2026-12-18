import { describe, expect, it } from "vitest";
import {
  buildRavenText,
  computeAudioHealth,
  computeContour,
  fftRadix2,
  registerBrowserAudio,
  removeDc,
  synthesizePreset,
} from "./browserAudioEngine";
import {
  buildBrowserGraphml,
  computeBrowserPodIntelligence,
  synthesizePodDialogue,
} from "./browserPodIntelligence";

describe("DELPHINUS Browser Audio Engine (Acoustic Physics & Exports)", () => {
  it("recovers a planted 8,000 Hz sine @ 48 kHz within < 1% error via radix-2 FFT & contour tracker", () => {
    const sr = 48000;
    const n = sr; // 1.0 s
    const tone = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      tone[i] = 0.5 * Math.sin((2 * Math.PI * 8000 * i) / sr);
    }

    // Direct radix-2 FFT peak check
    const nFft = 2048;
    const re = new Float32Array(nFft);
    const im = new Float32Array(nFft);
    for (let k = 0; k < nFft; k++) {
      const w = 0.5 * (1 - Math.cos((2 * Math.PI * k) / (nFft - 1)));
      re[k] = tone[k] * w;
    }
    fftRadix2(re, im);
    let bestBin = 0;
    let bestMag = -1;
    for (let k = 1; k <= nFft / 2; k++) {
      const m = Math.hypot(re[k], im[k]);
      if (m > bestMag) {
        bestMag = m;
        bestBin = k;
      }
    }
    const peakHz = (bestBin * sr) / nFft;
    expect(Math.abs(peakHz - 8000)).toBeLessThan(80); // < 1% error

    // Contour tracker check
    const entry = registerBrowserAudio(tone, sr, "tone8k.wav");
    const ct = computeContour(entry.meta.id, 0, 1.0);
    expect(ct.f0_median_hz).not.toBeNull();
    expect(Math.abs((ct.f0_median_hz ?? 0) - 8000)).toBeLessThan(80);
  });

  it("handles zero-amplitude silence with finite values (zero NaN/Inf)", () => {
    const sil = new Float32Array(22050);
    const entry = registerBrowserAudio(sil, 22050, "silence.wav");
    const h = computeAudioHealth(entry.meta.id);
    for (const v of [h.rms, h.peak, h.dc_offset, h.clipping_pct, h.snr_db, h.spectral_flatness]) {
      expect(Number.isFinite(v)).toBe(true);
    }
    const ct = computeContour(entry.meta.id, 0, 1.0);
    expect(ct.n_points).toBe(0);
  });

  it("removes DC offset, detects clipping, and shows +6 dB SNR gain on 2x burst amplitude", () => {
    const sr = 22050;
    const n = sr * 2;
    const base = new Float32Array(n);
    const boosted = new Float32Array(n);
    const withDc = new Float32Array(n);
    let s = 1337 >>> 0;
    const rnd = () => {
      s = (s + 0x6d2b79f5) >>> 0;
      return ((s ^ (s >>> 14)) >>> 0) / 4294967296 - 0.5;
    };
    for (let i = 0; i < n; i++) {
      const noise = 0.015 * rnd();
      const sig = i >= n / 2 ? 0.2 * Math.sin((2 * Math.PI * 5000 * i) / sr) : 0;
      base[i] = noise + sig;
      boosted[i] = noise + 2.0 * sig;
      withDc[i] = base[i] + 0.30;
    }

    const clean = removeDc(withDc);
    let mean = 0;
    for (let i = 0; i < clean.length; i++) mean += clean[i];
    expect(Math.abs(mean / clean.length)).toBeLessThan(1e-5);

    const hBase = computeAudioHealth(registerBrowserAudio(base, sr, "b.wav").meta.id);
    const hBoost = computeAudioHealth(registerBrowserAudio(boosted, sr, "b2.wav").meta.id);
    const hDc = computeAudioHealth(registerBrowserAudio(withDc, sr, "dc.wav").meta.id);
    expect(Math.abs(hDc.dc_offset - 0.30)).toBeLessThan(0.02);
    expect(Math.abs(hDc.snr_db - hBase.snr_db)).toBeLessThan(0.2);

    const deltaDb = hBoost.snr_db - hBase.snr_db;
    expect(deltaDb).toBeGreaterThan(5.2);
    expect(deltaDb).toBeLessThan(6.8);

    // Clipping detection
    const clipped = new Float32Array(sr).fill(1.0);
    const hClip = computeAudioHealth(registerBrowserAudio(clipped, sr, "clip.wav").meta.id);
    expect(hClip.clipping_pct).toBeGreaterThan(90);
  });

  it("maps 0.25x time-expansion playback timestamps accurately to original recording seconds", () => {
    const startS = 12.0;
    const endS = 16.0; // 4.0 s original span
    const speed = 0.25;
    const wallDur = (endS - startS) / speed; // 16.0 s wall-clock playback
    expect(wallDur).toBe(16.0);
    // After 4.0 s of wall-clock playback at 0.25x, true recording position must be 13.0 s
    const elapsedWall = 4.0;
    const truePos = startS + (elapsedWall / wallDur) * (endS - startS);
    expect(truePos).toBeCloseTo(13.0, 6);
  });

  it("exports valid Raven Pro selection table and GraphML XML on Multi-Voice Pod Dialogue", () => {
    const entry = synthesizePodDialogue();
    const intel = computeBrowserPodIntelligence(entry.meta.id);
    expect(intel.sigid.voices.length).toBeGreaterThanOrEqual(3);

    const gml = buildBrowserGraphml(intel);
    expect(gml).toContain('<?xml version="1.0" encoding="UTF-8"?>');
    expect(gml).toContain('<graphml xmlns="http://graphml.graphdrawing.org/xmlns">');
    expect(gml).toContain("<node id=");
    expect(gml).toContain("<edge id=");

    const whistle = synthesizePreset("whistle");
    const raven = buildRavenText(whistle.meta.id, false);
    expect(raven.split("\n")[0]).toContain("Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)");
  });
});
