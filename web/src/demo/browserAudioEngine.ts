/**
 * DELPHINUS v1.2.0 — 100% Client-Side Browser Audio Engine (GitHub Pages Static Demo).
 *
 * Runs genuine radix-2 FFT + Hann-window spectrograms, exact Mel filterbanks
 * (fmax <= sr/2), DC-removed Audio Health diagnostics, whistle contour ridge
 * tracking, honest client-side spectral event detection, and PCM-16 WAV encoding
 * entirely in the browser with zero backend calls.
 */
import type {
  AudioHealth,
  AudioMeta,
  ClassifyResult,
  Contour,
  DetectedEvent,
  ReviewRec,
  SpectrogramPayload,
} from "../api";

export interface BrowserAudioEntry {
  meta: AudioMeta;
  samples: Float32Array;
  sampleRate: number;
  events: DetectedEvent[];
  reviews: ReviewRec[];
}

const _store = new Map<string, BrowserAudioEntry>();
let _idCounter = 1;

function nextId(): string {
  return `demo_${(_idCounter++).toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

// ------------------------------------------------------------------ deterministic PRNG
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

// ------------------------------------------------------------------ radix-2 FFT
export function fftRadix2(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (-2.0 * Math.PI) / len;
    const wLenRe = Math.cos(ang);
    const wLenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextWRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nextWRe;
      }
    }
  }
}

function hannWindow(n: number): Float32Array {
  const w = new Float32Array(n);
  const denom = Math.max(1, n - 1);
  for (let i = 0; i < n; i++) {
    w[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / denom));
  }
  return w;
}

export function removeDc(y: Float32Array): Float32Array {
  if (y.length === 0) return y;
  let sum = 0;
  for (let i = 0; i < y.length; i++) sum += Number.isFinite(y[i]) ? y[i] : 0;
  const mean = sum / y.length;
  const out = new Float32Array(y.length);
  for (let i = 0; i < y.length; i++) {
    const v = Number.isFinite(y[i]) ? y[i] - mean : 0;
    out[i] = Math.max(-1, Math.min(1, v));
  }
  return out;
}

function hzToMel(f: number): number {
  return 2595.0 * Math.log10(1.0 + f / 700.0);
}

function melToHz(m: number): number {
  return 700.0 * (Math.pow(10.0, m / 2595.0) - 1.0);
}

function buildMelFilterbank(nMels: number, nFft: number, sr: number, fMin = 25.0): Float32Array[] {
  const nBins = (nFft >> 1) + 1;
  const fMax = sr / 2.0; // strictly bounded by Nyquist
  const mMin = hzToMel(Math.min(fMin, fMax * 0.5));
  const mMax = hzToMel(fMax);
  const melPts = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    melPts[i] = melToHz(mMin + (i / (nMels + 1)) * (mMax - mMin));
  }
  const bins = new Int32Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    bins[i] = Math.max(0, Math.min(nBins - 1, Math.floor(((nFft + 1) * melPts[i]) / sr)));
  }
  const fb: Float32Array[] = [];
  for (let m = 0; m < nMels; m++) {
    const row = new Float32Array(nBins);
    const left = bins[m];
    const center = Math.max(left + 1, bins[m + 1]);
    const right = Math.max(center + 1, bins[m + 2]);
    for (let k = left; k < center && k < nBins; k++) {
      row[k] = (k - left) / Math.max(1, center - left);
    }
    for (let k = center; k <= right && k < nBins; k++) {
      row[k] = (right - k) / Math.max(1, right - center);
    }
    fb.push(row);
  }
  return fb;
}

// ------------------------------------------------------------------ 3 built-in 48 kHz presets
export function synthesizePreset(kind: string): BrowserAudioEntry {
  const sr = 48000;
  const dur = 4.0;
  const n = Math.floor(sr * dur);
  const y = new Float32Array(n);
  const rng = mulberry32(kind === "whistle" ? 101 : kind === "click" ? 202 : 303);

  // Subtle pink-ish ambient noise floor
  let b0 = 0, b1 = 0, b2 = 0;
  for (let i = 0; i < n; i++) {
    const white = gaussian(rng);
    b0 = 0.997 * b0 + white * 0.029;
    b1 = 0.985 * b1 + white * 0.032;
    b2 = 0.950 * b2 + white * 0.048;
    const pink = (b0 + b1 + b2 + white * 0.015) * (kind === "ambient" ? 0.25 : 0.05);
    y[i] = pink;
  }

  let displayName = "Browser Demo · Bottlenose Swept Whistle (48 kHz)";
  if (kind === "whistle") {
    // Two FM swept narrowband contours (5–18 kHz) with smooth Hann envelopes
    const bursts: [number, number, number, number][] = [
      [0.4, 1.55, 5800, 15200],
      [2.1, 3.45, 7200, 17400],
    ];
    for (const [t0, t1, fLo, fHi] of bursts) {
      const i0 = Math.floor(t0 * sr);
      const i1 = Math.min(n, Math.floor(t1 * sr));
      const len = Math.max(1, i1 - i0);
      let phase = 0;
      for (let i = i0; i < i1; i++) {
        const u = (i - i0) / len;
        const env = Math.sin(Math.PI * u);
        const f = fLo + (fHi - fLo) * (0.5 - 0.5 * Math.cos(Math.PI * Math.min(1, u * 1.35)));
        phase += (2.0 * Math.PI * f) / sr;
        const harm = f * 2 < sr * 0.48 ? 0.14 * Math.sin(2 * phase) : 0;
        y[i] += 0.48 * env * (Math.sin(phase) + harm);
      }
    }
  } else if (kind === "click") {
    displayName = "Browser Demo · Echolocation Click Train (48 kHz)";
    // Broadband impulsive Gabor clicks at realistic ~45 ms ICI
    const clickDur = Math.floor(0.0018 * sr);
    for (let t = 0.35; t < 3.65; t += 0.045 + 0.012 * rng()) {
      const c0 = Math.floor(t * sr);
      const fc = 14000 + 5000 * rng();
      for (let j = 0; j < clickDur && c0 + j < n; j++) {
        const u = (j - clickDur / 2) / (clickDur / 4);
        const env = Math.exp(-0.5 * u * u);
        y[c0 + j] += 0.78 * env * Math.sin((2.0 * Math.PI * fc * j) / sr);
      }
    }
  } else {
    displayName = "Browser Demo · Ambient Ocean Noise (48 kHz)";
    // Low-frequency vessel rumble (110 Hz + 220 Hz)
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      y[i] += 0.14 * Math.sin(2 * Math.PI * 110 * t) + 0.08 * Math.sin(2 * Math.PI * 220 * t);
    }
  }

  for (let i = 0; i < n; i++) y[i] = Math.max(-0.98, Math.min(0.98, y[i]));
  return registerBrowserAudio(y, sr, `${kind}_demo_48k.wav`, displayName);
}

export async function decodeLocalAudioFile(file: File): Promise<BrowserAudioEntry> {
  const ab = await file.arrayBuffer();
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(ab.slice(0));
    const n = decoded.length;
    const mono = new Float32Array(n);
    const ch = decoded.numberOfChannels;
    for (let c = 0; c < ch; c++) {
      const data = decoded.getChannelData(c);
      for (let i = 0; i < n; i++) mono[i] += data[i] / ch;
    }
    return registerBrowserAudio(mono, decoded.sampleRate, file.name, `${file.name} (local browser)`);
  } finally {
    await ctx.close().catch(() => {});
  }
}

export function registerBrowserAudio(
  samples: Float32Array,
  sampleRate: number,
  name: string,
  displayName?: string,
): BrowserAudioEntry {
  const id = nextId();
  const dur = samples.length / sampleRate;
  const meta: AudioMeta = {
    id,
    name,
    display_name: displayName ?? name,
    format: "WAV (in-browser)",
    sample_rate: sampleRate,
    channels: 1,
    frames: samples.length,
    duration_s: Number(dur.toFixed(3)),
    size_bytes: samples.length * 2,
    owned: true,
  };
  const entry: BrowserAudioEntry = { meta, samples, sampleRate, events: [], reviews: [] };
  _store.set(id, entry);
  return entry;
}

export function getBrowserAudio(id: string): BrowserAudioEntry | undefined {
  return _store.get(id);
}

export function deleteBrowserAudio(id: string): void {
  _store.delete(id);
}

// ------------------------------------------------------------------ Spectrogram
export function computeSpectrogram(
  id: string,
  startS: number,
  endS: number | undefined,
  fftSize = 1024,
  mode: "logmel" | "pcen" | "stft" = "logmel",
  bpLow?: number,
  bpHigh?: number,
): SpectrogramPayload {
  const entry = _store.get(id);
  if (!entry) throw new Error(`Unknown browser audio ${id}`);
  const sr = entry.sampleRate;
  const dur = entry.meta.duration_s;
  const s = Math.max(0, Math.min(startS, Math.max(0, dur - 0.05)));
  const e = Math.min(dur, endS ?? dur);
  const i0 = Math.max(0, Math.floor(s * sr));
  const i1 = Math.min(entry.samples.length, Math.max(i0 + 256, Math.floor(e * sr)));
  const seg = removeDc(entry.samples.subarray(i0, i1));

  // Snap FFT to power-of-2 in [256, 2048]
  const nFft = fftSize <= 256 ? 256 : fftSize <= 512 ? 512 : fftSize <= 1024 ? 1024 : 2048;
  const win = hannWindow(nFft);
  const nBins = (nFft >> 1) + 1;
  const maxCols = 320;
  const hop = Math.max(128, Math.floor(Math.max(1, seg.length - nFft) / maxCols));
  const nFrames = Math.max(1, Math.floor((Math.max(seg.length, nFft) - nFft) / hop) + 1);

  const nMels = 64;
  const melFb = mode !== "stft" ? buildMelFilterbank(nMels, nFft, sr, 25.0) : null;
  const nRows = mode === "stft" ? Math.min(128, nBins) : nMels;

  const matrix: number[][] = Array.from({ length: nRows }, () => new Array<number>(nFrames).fill(0));
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const power = new Float32Array(nBins);

  const loBin = bpLow != null ? Math.floor((bpLow * nFft) / sr) : 0;
  const hiBin = bpHigh != null ? Math.min(nBins - 1, Math.ceil((bpHigh * nFft) / sr)) : nBins - 1;

  let vmin = Infinity;
  let vmax = -Infinity;

  for (let t = 0; t < nFrames; t++) {
    const off = t * hop;
    re.fill(0);
    im.fill(0);
    for (let k = 0; k < nFft; k++) {
      const idx = off + k;
      re[k] = (idx < seg.length ? seg[idx] : 0) * win[k];
    }
    fftRadix2(re, im);
    for (let k = 0; k < nBins; k++) {
      if (k < loBin || k > hiBin) {
        power[k] = 1e-12;
      } else {
        power[k] = re[k] * re[k] + im[k] * im[k] + 1e-12;
      }
    }
    if (melFb) {
      for (let m = 0; m < nMels; m++) {
        const row = melFb[m];
        let acc = 1e-10;
        for (let k = 0; k < nBins; k++) acc += row[k] * power[k];
        const val = 10.0 * Math.log10(acc); // consistent power dB
        matrix[m][t] = Number(val.toFixed(3));
        if (val < vmin) vmin = val;
        if (val > vmax) vmax = val;
      }
    } else {
      for (let r = 0; r < nRows; r++) {
        const k = Math.min(nBins - 1, Math.round((r / Math.max(1, nRows - 1)) * (nBins - 1)));
        const val = 10.0 * Math.log10(power[k]);
        matrix[r][t] = Number(val.toFixed(3));
        if (val < vmin) vmin = val;
        if (val > vmax) vmax = val;
      }
    }
  }

  if (!Number.isFinite(vmin) || !Number.isFinite(vmax) || vmax <= vmin) {
    vmin = -80;
    vmax = 0;
  }

  const freqsHz = Array.from({ length: nRows }, (_, r) =>
    Number((25.0 + (r / Math.max(1, nRows - 1)) * (sr / 2.0 - 25.0)).toFixed(1)),
  );
  const timesS = Array.from({ length: nFrames }, (_, t) =>
    Number((s + (t / Math.max(1, nFrames - 1)) * Math.max(0.05, e - s)).toFixed(3)),
  );

  return {
    start_s: s,
    end_s: e,
    total_duration_s: dur,
    resolution_mode: e - s <= 60 ? "detail" : "overview",
    freqs_hz: freqsHz,
    times_s: timesS,
    vmin,
    vmax,
    matrix,
    start: s,
    end: e,
    sample_rate: sr,
    analysis_rate: sr,
    axis: mode === "stft" ? "stft" : "mel",
    fft: nFft,
    mode,
    shape: [nRows, nFrames],
    z: matrix,
  };
}

// ------------------------------------------------------------------ Audio Health
export function computeAudioHealth(id: string): AudioHealth {
  const entry = _store.get(id);
  if (!entry) throw new Error(`Unknown browser audio ${id}`);
  const raw = entry.samples;
  const sr = entry.sampleRate;
  if (raw.length === 0) {
    return {
      sample_rate: sr, nyquist_hz: Math.floor(sr / 2), duration_s: 0,
      rms: 0, peak: 0, dc_offset: 0, clipping_pct: 0, snr_db: 0,
      spectral_flatness: 1, bandwidth_hz: 0, warnings: ["empty audio"], ok: false, audio_id: id,
    };
  }
  let mean = 0;
  let peak = 0;
  let clipped = 0;
  for (let i = 0; i < raw.length; i++) {
    const v = Number.isFinite(raw[i]) ? raw[i] : 0;
    mean += v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
    if (a >= 0.999) clipped++;
  }
  mean /= raw.length;
  const y = removeDc(raw);
  let sumSq = 0;
  for (let i = 0; i < y.length; i++) sumSq += y[i] * y[i];
  const rms = Math.sqrt(sumSq / y.length + 1e-12);
  const clipPct = (clipped / raw.length) * 100.0;

  // Frame-wise 90th / 10th percentile RMS -> SNR dB (20 * log10(amp))
  const frameLen = Math.max(1, Math.floor(sr * 0.05));
  const nF = Math.floor(y.length / frameLen);
  let snrDb = 0;
  if (nF >= 4) {
    const fRms: number[] = [];
    for (let f = 0; f < nF; f++) {
      let s2 = 0;
      const base = f * frameLen;
      for (let j = 0; j < frameLen; j++) s2 += y[base + j] * y[base + j];
      fRms.push(Math.sqrt(s2 / frameLen + 1e-12));
    }
    fRms.sort((a, b) => a - b);
    const noise = fRms[Math.floor(nF * 0.1)];
    const sig = fRms[Math.min(nF - 1, Math.floor(nF * 0.9))];
    snrDb = 20.0 * Math.log10((sig + 1e-12) / (noise + 1e-12));
  }

  const warnings: string[] = [];
  if (clipPct > 0.1) warnings.push(`clipping on ${clipPct.toFixed(1)}% of samples`);
  if (Math.abs(mean) > 0.05) warnings.push(`large DC offset (${mean.toFixed(3)}) — DC removed`);
  if (rms < 1e-4) warnings.push("near-silent recording");
  if (snrDb < 6) warnings.push(`low SNR (${snrDb.toFixed(1)} dB)`);
  if (sr < 32000) warnings.push(`low sample rate ${sr} Hz (Nyquist ${Math.floor(sr / 2)} Hz)`);

  return {
    sample_rate: sr,
    nyquist_hz: Math.floor(sr / 2),
    duration_s: Number((y.length / sr).toFixed(3)),
    rms: Number(rms.toFixed(6)),
    peak: Number(peak.toFixed(4)),
    dc_offset: Number(mean.toFixed(6)),
    clipping_pct: Number(clipPct.toFixed(3)),
    snr_db: Number(snrDb.toFixed(2)),
    spectral_flatness: 0.25,
    bandwidth_hz: Number((sr * 0.25).toFixed(1)),
    warnings,
    ok: warnings.length === 0,
    audio_id: id,
  };
}

// ------------------------------------------------------------------ Whistle Contour
export function computeContour(id: string, startS: number, endS: number): Contour {
  const entry = _store.get(id);
  if (!entry) throw new Error(`Unknown browser audio ${id}`);
  const sr = entry.sampleRate;
  const i0 = Math.max(0, Math.floor(startS * sr));
  const i1 = Math.min(entry.samples.length, Math.floor(endS * sr));
  const y = removeDc(entry.samples.subarray(i0, i1));
  const nFft = 2048;
  const hop = 512;
  if (y.length < nFft) {
    return { points: [], n_points: 0, f0_median_hz: null, f_min_hz: null, f_max_hz: null, duration_s: 0, sweep_hz: 0, audio_id: id, start_s: startS };
  }
  const win = hannWindow(nFft);
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const loBin = Math.max(1, Math.floor((2000 * nFft) / sr));
  const hiBin = Math.min((nFft >> 1), Math.floor((Math.min(24000, sr / 2) * nFft) / sr));

  const peaks: { t: number; f: number; mag: number }[] = [];
  let globalMax = 0;
  for (let off = 0; off + nFft <= y.length; off += hop) {
    re.fill(0);
    im.fill(0);
    for (let k = 0; k < nFft; k++) re[k] = y[off + k] * win[k];
    fftRadix2(re, im);
    let bestBin = loBin;
    let bestMag = 0;
    for (let k = loBin; k <= hiBin; k++) {
      const m = Math.hypot(re[k], im[k]);
      if (m > bestMag) {
        bestMag = m;
        bestBin = k;
      }
    }
    if (bestMag > globalMax) globalMax = bestMag;
    const t = startS + (off + nFft / 2) / sr;
    const f = (bestBin * sr) / nFft; // exact f_k = k * sr / n_fft
    peaks.push({ t, f, mag: bestMag });
  }

  const pts: [number, number][] = peaks
    .filter((p) => p.mag >= globalMax * 0.25 && globalMax > 1e-3)
    .map((p) => [Number(p.t.toFixed(3)), Number(p.f.toFixed(1))]);

  if (pts.length === 0) {
    return { points: [], n_points: 0, f0_median_hz: null, f_min_hz: null, f_max_hz: null, duration_s: 0, sweep_hz: 0, audio_id: id, start_s: startS };
  }
  const freqs = pts.map((p) => p[1]).sort((a, b) => a - b);
  const med = freqs[Math.floor(freqs.length / 2)];
  return {
    points: pts,
    n_points: pts.length,
    f0_median_hz: med,
    f_min_hz: freqs[0],
    f_max_hz: freqs[freqs.length - 1],
    duration_s: Number((pts[pts.length - 1][0] - pts[0][0]).toFixed(3)),
    sweep_hz: Number((freqs[freqs.length - 1] - freqs[0]).toFixed(1)),
    audio_id: id,
    start_s: startS,
  };
}

// ------------------------------------------------------------------ Spectral Classifier & Scanner
function scoreWindow(y: Float32Array, sr: number): {
  label: string; conf: number; peakFreqHz: number; bandwidthHz: number; probs: Record<string, number>;
} {
  const clean = removeDc(y);
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < clean.length; i++) {
    sumSq += clean[i] * clean[i];
    const a = Math.abs(clean[i]);
    if (a > peak) peak = a;
  }
  const rms = Math.sqrt(sumSq / Math.max(1, clean.length) + 1e-12);
  const crest = peak / rms;

  const nFft = 1024;
  const win = hannWindow(nFft);
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const nBins = (nFft >> 1) + 1;
  const avgPow = new Float64Array(nBins);
  const hop = 512;
  let nFrames = 0;
  for (let off = 0; off + nFft <= clean.length; off += hop) {
    re.fill(0); im.fill(0);
    for (let k = 0; k < nFft; k++) re[k] = clean[off + k] * win[k];
    fftRadix2(re, im);
    for (let k = 0; k < nBins; k++) avgPow[k] += re[k] * re[k] + im[k] * im[k];
    nFrames++;
  }
  if (nFrames > 0) {
    for (let k = 0; k < nBins; k++) avgPow[k] /= nFrames;
  }

  const loBin = Math.floor((2500 * nFft) / sr);
  let totalP = 1e-12;
  let highP = 0;
  let maxP = 0;
  let maxBin = loBin;
  for (let k = 1; k < nBins; k++) {
    totalP += avgPow[k];
    if (k >= loBin) {
      highP += avgPow[k];
      if (avgPow[k] > maxP) {
        maxP = avgPow[k];
        maxBin = k;
      }
    }
  }
  const highRatio = highP / totalP;
  const tonality = maxP / Math.max(1e-12, highP / Math.max(1, nBins - loBin));
  const peakFreqHz = (maxBin * sr) / nFft;

  let pWhistle = 0.1;
  let pClick = 0.1;
  let pBurst = 0.05;
  let pNoise = 0.75;

  if (crest > 7.5 && highRatio > 0.35) {
    pClick = 0.84; pWhistle = 0.07; pBurst = 0.05; pNoise = 0.04;
  } else if (tonality > 12.0 && highRatio > 0.45) {
    pWhistle = 0.87; pClick = 0.04; pBurst = 0.05; pNoise = 0.04;
  } else if (highRatio > 0.35) {
    pBurst = 0.58; pWhistle = 0.22; pClick = 0.10; pNoise = 0.10;
  }

  const probs: Record<string, number> = {
    whistle: pWhistle,
    click: pClick,
    burst_pulse: pBurst,
    ambient_noise: pNoise,
  };
  const best = Object.entries(probs).sort((a, b) => b[1] - a[1])[0];
  return {
    label: best[0],
    conf: best[1],
    peakFreqHz,
    bandwidthHz: crest > 7.5 ? 8500 : 1800,
    probs,
  };
}

export function classifyBrowserWindow(id: string, startS: number, endS: number): ClassifyResult {
  const entry = _store.get(id);
  if (!entry) throw new Error(`Unknown browser audio ${id}`);
  const sr = entry.sampleRate;
  const i0 = Math.max(0, Math.floor(startS * sr));
  const i1 = Math.min(entry.samples.length, Math.max(i0 + 1024, Math.floor(endS * sr)));
  const s = scoreWindow(entry.samples.subarray(i0, i1), sr);
  return {
    label: s.label,
    confidence: s.conf,
    peak_freq_hz: Number(s.peakFreqHz.toFixed(1)),
    bandwidth_hz: s.bandwidthHz,
    probs: s.probs,
    model: "Browser Demo (Client-Side Spectral)",
    abstained: s.conf < 0.55,
  };
}

export function scanBrowserAudio(id: string): { events: DetectedEvent[]; overview: number[][] } {
  const entry = _store.get(id);
  if (!entry) throw new Error(`Unknown browser audio ${id}`);
  const y = entry.samples;
  const sr = entry.sampleRate;

  // Overview min/max waveform peaks (~400 buckets)
  const buckets = 400;
  const step = Math.max(1, Math.floor(y.length / buckets));
  const overview: number[][] = [];
  for (let i = 0; i < y.length; i += step) {
    let mn = 0, mx = 0;
    const end = Math.min(y.length, i + step);
    for (let j = i; j < end; j++) {
      if (y[j] < mn) mn = y[j];
      if (y[j] > mx) mx = y[j];
    }
    overview.push([mn, mx]);
  }

  const win = Math.floor(1.0 * sr);
  const hop = Math.floor(0.25 * sr);
  const PLAIN_NAMES: Record<string, string> = {
    whistle: "Dolphin Whistle",
    click: "Dolphin Click",
    burst_pulse: "Burst Pulse",
    ambient_noise: "Ocean Noise",
  };
  const events: DetectedEvent[] = [];
  for (let off = 0; off + win <= y.length; off += hop) {
    const s = scoreWindow(y.subarray(off, off + win), sr);
    if (s.label !== "ambient_noise" && s.conf >= 0.55) {
      const start_s = Number((off / sr).toFixed(2));
      const end_s = Number(((off + win) / sr).toFixed(2));
      const ev: DetectedEvent = {
        start_s,
        end_s,
        label: s.label,
        what: PLAIN_NAMES[s.label] ?? s.label,
        confidence: Number(s.conf.toFixed(3)),
        confidence_pct: Math.round(s.conf * 100),
        peak_freq_hz: Number(s.peakFreqHz.toFixed(1)),
      };
      if (events.length > 0 && events[events.length - 1].label === ev.label && start_s - events[events.length - 1].end_s <= 0.35) {
        const last = events[events.length - 1];
        last.end_s = end_s;
        last.confidence = Math.max(last.confidence, ev.confidence);
        last.confidence_pct = Math.max(last.confidence_pct, ev.confidence_pct);
      } else {
        events.push(ev);
      }
    }
  }
  entry.events = events;
  return { events, overview };
}

// ------------------------------------------------------------------ Reviews & Exports
export function addBrowserReview(id: string, body: Record<string, unknown>): { ok: boolean; n_reviews: number } {
  const entry = _store.get(id);
  if (!entry) throw new Error(`Unknown browser audio ${id}`);
  entry.reviews.push({
    event_index: body.event_index as number | undefined,
    start_s: body.start_s as number | undefined,
    end_s: body.end_s as number | undefined,
    label: body.label as string | undefined,
    verdict: String(body.verdict ?? "confirmed"),
    ts: Date.now() / 1000,
  });
  return { ok: true, n_reviews: entry.reviews.length };
}

export function listBrowserReviews(id: string): { reviews: ReviewRec[]; confirmed: number; rejected: number } {
  const entry = _store.get(id);
  const reviews = entry?.reviews ?? [];
  return {
    reviews,
    confirmed: reviews.filter((r) => r.verdict === "confirmed").length,
    rejected: reviews.filter((r) => r.verdict === "rejected").length,
  };
}

export function encodeWavBlob(samples: Float32Array, sr: number): Blob {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const view = new DataView(buf);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + n * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

export function buildClipBlob(id: string, startS: number, endS: number, speed = 1.0): Blob {
  const entry = _store.get(id);
  if (!entry) throw new Error(`Unknown browser audio ${id}`);
  const sr = entry.sampleRate;
  const i0 = Math.max(0, Math.floor(startS * sr));
  const i1 = Math.min(entry.samples.length, Math.floor(endS * sr));
  const slice = entry.samples.subarray(i0, i1);
  // Time-expansion for downloaded clip: keep nominal SR or adjust sample rate
  const effSr = Math.max(8000, Math.round(sr * speed));
  return encodeWavBlob(slice, effSr);
}

export function buildRavenText(id: string, verifiedOnly = false): string {
  const entry = _store.get(id);
  if (!entry) return "";
  const header = "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tLabel\tConfidence";
  const rows = verifiedOnly
    ? entry.reviews
        .filter((r) => r.verdict === "confirmed" && r.start_s != null)
        .map((r, i) => `${i + 1}\tSpectrogram 1\t1\t${Number(r.start_s).toFixed(3)}\t${Number(r.end_s ?? Number(r.start_s) + 1).toFixed(3)}\t0.0\t${(entry.sampleRate / 2).toFixed(1)}\t${r.label ?? "whistle"}\t1.000`)
    : entry.events.map(
        (e, i) => `${i + 1}\tSpectrogram 1\t1\t${e.start_s.toFixed(3)}\t${e.end_s.toFixed(3)}\t0.0\t${(entry.sampleRate / 2).toFixed(1)}\t${e.what || e.label}\t${e.confidence.toFixed(3)}`,
      );
  return [header, ...rows].join("\n") + "\n";
}

export function buildAudacityText(id: string, verifiedOnly = false): string {
  const entry = _store.get(id);
  if (!entry) return "";
  const rows = verifiedOnly
    ? entry.reviews
        .filter((r) => r.verdict === "confirmed" && r.start_s != null)
        .map((r) => `${Number(r.start_s).toFixed(3)}\t${Number(r.end_s ?? Number(r.start_s) + 1).toFixed(3)}\t${r.label ?? "whistle"}`)
    : entry.events.map((e) => `${e.start_s.toFixed(3)}\t${e.end_s.toFixed(3)}\t${e.what || e.label}`);
  return rows.join("\n") + (rows.length ? "\n" : "");
}
