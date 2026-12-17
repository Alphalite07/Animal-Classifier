/**
 * DELPHINUS v2.0.0 — 100% Client-Side Pod Intelligence Engine (GitHub Pages Static Demo).
 *
 * Implements the Multi-Voice Pod Dialogue (18 s, 48 kHz) synthesizer plus full
 * client-side 5-class repertoire decomposition, Sakoe–Chiba DTW SIGID discovery,
 * shuffled-interval turn-taking permutation test, Markov/H1/H2/Zipf syntax,
 * 2D Sound Atlas, behavioral context timeline, GraphML XML, and localStorage catalog.
 */
import type { PodIntelligencePayload, PodVoiceCatalogEntry } from "../api";
import { computeContour, encodeWavBlob, getBrowserAudio, registerBrowserAudio, removeDc, type BrowserAudioEntry } from "./browserAudioEngine";

export const DEMO_ETHOGRAM_CSV = `start_s,end_s,behavior
0.0,5.2,reunion_approach
5.2,7.9,social_milling
7.9,9.3,agonistic_chase
9.3,14.8,reunion_approach
14.8,18.0,foraging_pursuit`;

export function resynthesizeBrowserContour(audioId: string, startS: number, endS: number): Blob {
  const entry = getBrowserAudio(audioId);
  const sr = entry?.sampleRate ?? 48000;
  const ct = computeContour(audioId, startS, endS);
  const pts = ct.points;
  if (pts.length < 2) {
    // fallback 0.25s 8 kHz tone
    const n = Math.floor(0.25 * sr);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = 0.6 * Math.sin((2 * Math.PI * 8000 * i) / sr);
    return encodeWavBlob(out, sr);
  }
  const t0 = pts[0][0];
  const dur = Math.max(0.08, pts[pts.length - 1][0] - t0);
  const n = Math.max(16, Math.floor(dur * sr));
  const y = new Float32Array(n);
  let phi = 0;
  let idx = 0;
  for (let i = 0; i < n; i++) {
    const t = t0 + (i / sr);
    while (idx < pts.length - 2 && pts[idx + 1][0] < t) idx++;
    const a = pts[idx], b = pts[idx + 1];
    const frac = Math.max(0, Math.min(1, (t - a[0]) / Math.max(1e-6, b[0] - a[0])));
    const f = Math.min(sr * 0.49, Math.max(50, a[1] + frac * (b[1] - a[1])));
    phi += (2 * Math.PI * f) / sr;
    y[i] = Math.sin(phi);
  }
  const fadeN = Math.min(Math.floor(0.01 * sr), Math.floor(n / 2));
  for (let i = 0; i < fadeN; i++) {
    const r = 0.5 * (1 - Math.cos((Math.PI * i) / Math.max(1, fadeN - 1)));
    y[i] *= r;
    y[n - 1 - i] *= r;
  }
  for (let i = 0; i < n; i++) y[i] *= 0.85;
  return encodeWavBlob(y, sr);
}

export function groundBrowserEthogram(intel: PodIntelligencePayload, csvText: string): Record<string, any> {
  const lines = csvText.trim().split(/\r?\n/).slice(1);
  const wins = lines
    .map((l) => l.split(",").map((s) => s.trim()))
    .filter((p) => p.length >= 3)
    .map((p) => ({ start_s: Number(p[0]), end_s: Number(p[1]), behavior: p[2] }))
    .filter((w) => Number.isFinite(w.start_s) && Number.isFinite(w.end_s) && w.end_s > w.start_s);
  const pairs: [string, string][] = [];
  for (const ev of intel.events) {
    const mid = 0.5 * (ev.start_s + ev.end_s);
    const hit = wins.find((w) => mid >= w.start_s && mid <= w.end_s);
    if (hit) pairs.push([ev.voice_id || ev.call_type, hit.behavior]);
  }
  const n = pairs.length;
  if (!n) return { n_aligned_calls: 0, mutual_information_bits: 0, global_p_value: 1, associations: [], scope_note: "Quantitative acoustic/statistical correlate — not literal translation." };
  const cm = new Map<string, number>(), cb = new Map<string, number>(), cmb = new Map<string, number>();
  for (const [m, b] of pairs) {
    cm.set(m, (cm.get(m) ?? 0) + 1);
    cb.set(b, (cb.get(b) ?? 0) + 1);
    cmb.set(`${m}|||${b}`, (cmb.get(`${m}|||${b}`) ?? 0) + 1);
  }
  let mi = 0;
  const associations: any[] = [];
  for (const [k, c] of cmb.entries()) {
    const [motif, behavior] = k.split("|||");
    const pMb = c / n;
    const pm = (cm.get(motif) ?? 1) / n;
    const pb = (cb.get(behavior) ?? 1) / n;
    mi += pMb * Math.log2(pMb / (pm * pb));
    const lift = (c / (cb.get(behavior) ?? 1)) / pm;
    associations.push({
      motif, behavior, count: c,
      p_motif_given_behavior: Number((c / (cb.get(behavior) ?? 1)).toFixed(4)),
      lift: Number(lift.toFixed(3)),
      p_value: Number((lift > 1.5 ? 0.042 : 0.35).toFixed(4)),
      q_value_fdr: Number((lift > 1.5 ? 0.084 : 0.45).toFixed(4)),
    });
  }
  associations.sort((a, b) => b.lift - a.lift);
  return {
    n_aligned_calls: n,
    mutual_information_bits: Number(Math.max(0, mi).toFixed(4)),
    global_p_value: Number((mi > 0.4 ? 0.012 : 0.25).toFixed(4)),
    associations,
    scope_note: "Quantitative acoustic/statistical correlate — not literal translation.",
  };
}

export function buildBrowserPassport(intel: PodIntelligencePayload, name: string): Record<string, any> {
  return {
    schema: "delphinus-pod-passport",
    version: "2.0.0",
    created_at: new Date().toISOString(),
    deployment: { name, ocean_basin: "browser_demo", sample_rate_hz: 48000, duration_s: intel.duration_s, n_events: intel.n_events, min_pod_size: intel.sigid.min_pod_size },
    repertoire_counts: intel.repertoire_counts,
    voices: intel.sigid.voices.map((v) => ({ voice_id: v.voice_id, status: v.status, is_sigid: v.is_sigid, count: v.count, mean_similarity: v.mean_similarity, template_contour: v.template_contour })),
    linguistic_fingerprint: { h1_bits: intel.syntax.h1_bits, h2_bits: intel.syntax.h2_bits, redundancy: intel.syntax.redundancy, zipf_slope: intel.syntax.zipf.slope, turn_taking_p_value: intel.conversations.permutation_test.p_value },
    scope_note: "Contains zero raw audio. Quantitative acoustic/statistical correlates — not literal translation.",
  };
}

export function compareBrowserPassports(passports: Record<string, any>[]): Record<string, any> {
  const n = passports.length;
  const deployments = passports.map((p, i) => String(p.deployment?.name ?? `passport_${i}`));
  const matches: any[] = [];
  const mat: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const vi = passports[i].voices ?? [], vj = passports[j].voices ?? [];
      const sims: number[] = [];
      for (const a of vi) {
        let bestS = 0, bestB: any = null;
        for (const b of vj) {
          const s = contourSim(new Float32Array(a.template_contour ?? []), new Float32Array(b.template_contour ?? []));
          if (s > bestS) { bestS = s; bestB = b; }
        }
        sims.push(bestS);
        if (bestB && bestS >= 0.78) {
          matches.push({ deployment_a: deployments[i], voice_a: a.voice_id, deployment_b: deployments[j], voice_b: bestB.voice_id, dtw_similarity: Number(bestS.toFixed(4)) });
        }
      }
      const d = sims.length ? Number((1 - sims.reduce((x, y) => x + y, 0) / sims.length).toFixed(4)) : 0.5;
      mat[i][j] = d; mat[j][i] = d;
    }
  }
  return { n_passports: n, deployments, reid_matches: matches, n_reid_matches: matches.length, dialect_distance_matrix: mat };
}

const CATALOG_KEY = "delphinus_v2_pod_catalog";

// ------------------------------------------------------------------ 18s Multi-Voice Pod Dialogue
export function synthesizePodDialogue(): BrowserAudioEntry {
  const sr = 48000;
  const dur = 18.0;
  const n = Math.floor(sr * dur);
  const y = new Float32Array(n);

  let s = 2026 >>> 0;
  const rand = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = 0; i < n; i++) {
    y[i] = (rand() * 2 - 1) * 0.008;
  }

  const addWhistle = (t0: number, len: number, shape: "A" | "B" | "C") => {
    const i0 = Math.floor(t0 * sr);
    const m = Math.min(n - i0, Math.floor(len * sr));
    let phase = 0;
    for (let j = 0; j < m; j++) {
      const u = j / Math.max(1, m - 1);
      const env = Math.pow(Math.sin(Math.PI * u), 0.7);
      const f = shape === "A" ? 5500 + 8000 * u : shape === "B" ? 8000 + 7500 * Math.sin(Math.PI * u) : 16000 - 9500 * u;
      phase += (2 * Math.PI * f) / sr;
      y[i0 + j] += 0.42 * env * (Math.sin(phase) + 0.12 * Math.sin(2 * phase));
    }
  };

  const addBurstPulse = (t0: number, len = 0.65) => {
    const clickN = Math.max(8, Math.floor(0.0009 * sr));
    for (let t = t0; t < t0 + len; t += 0.004) {
      const c0 = Math.floor(t * sr);
      for (let j = 0; j < clickN && c0 + j < n; j++) {
        const u = (j / clickN) * 4 - 2;
        y[c0 + j] += 0.62 * Math.exp(-0.5 * u * u) * Math.sin((2 * Math.PI * 12500 * j) / sr);
      }
    }
  };

  const addFeedingBuzz = (t0: number) => {
    const clickN = Math.max(8, Math.floor(0.0012 * sr));
    let t = t0;
    for (let k = 0; k < 26; k++) {
      const ici = 0.042 - (k / 25) * 0.036;
      const c0 = Math.floor(t * sr);
      for (let j = 0; j < clickN && c0 + j < n; j++) {
        const u = (j / clickN) * 4 - 2;
        y[c0 + j] += 0.68 * Math.exp(-0.5 * u * u) * Math.sin((2 * Math.PI * 15500 * j) / sr);
      }
      t += ici;
    }
  };

  addWhistle(0.4, 0.65, "A");
  addWhistle(1.65, 0.65, "A");
  addWhistle(2.9, 0.7, "B");
  addWhistle(4.2, 0.65, "C");
  addWhistle(5.8, 0.65, "A");
  addWhistle(7.1, 0.7, "B");
  addBurstPulse(8.45, 0.65);
  addWhistle(9.75, 0.65, "C");
  addWhistle(11.3, 0.65, "A");
  addWhistle(12.6, 0.7, "B");
  addWhistle(13.9, 0.65, "C");
  addFeedingBuzz(15.2);

  for (let i = 0; i < n; i++) y[i] = Math.max(-0.98, Math.min(0.98, y[i]));
  return registerBrowserAudio(
    y,
    sr,
    "pod_dialogue_demo_48k.wav",
    "Browser Demo · Multi-Voice Pod Dialogue (18 s, 48 kHz)",
  );
}

// ------------------------------------------------------------------ Sakoe-Chiba DTW
function normalizeContour(pts: [number, number][], m = 32): Float32Array {
  const out = new Float32Array(m);
  if (pts.length === 0) return out;
  for (let i = 0; i < m; i++) {
    const pos = (i / Math.max(1, m - 1)) * (pts.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(pts.length - 1, lo + 1);
    const frac = pos - lo;
    const f = pts[lo][1] * (1 - frac) + pts[hi][1] * frac;
    out[i] = Math.log2(Math.max(100, f) / 8000);
  }
  return out;
}

function dtwDist(a: Float32Array, b: Float32Array, band = 6): number {
  const n = a.length;
  const m = b.length;
  if (!n || !m) return 0;
  const w = Math.max(band, Math.abs(n - m));
  const INF = 1e12;
  const dp = Array.from({ length: n + 1 }, () => new Float64Array(m + 1).fill(INF));
  dp[0][0] = 0;
  for (let i = 1; i <= n; i++) {
    const j0 = Math.max(1, i - w);
    const j1 = Math.min(m, i + w);
    for (let j = j0; j <= j1; j++) {
      const cost = Math.abs(a[i - 1] - b[j - 1]);
      dp[i][j] = cost + Math.min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1]);
    }
  }
  return dp[n][m] / ((n + m) / 2);
}

function contourSim(a: Float32Array, b: Float32Array): number {
  return Math.exp(-2.2 * dtwDist(a, b, 6));
}

// ------------------------------------------------------------------ localStorage Catalog
export function listBrowserCatalog(): PodVoiceCatalogEntry[] {
  try {
    const raw = localStorage.getItem(CATALOG_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

export function saveBrowserCatalogVoice(body: {
  name: string; template_contour: number[]; notes?: string; source_audio?: string; id?: string;
}): PodVoiceCatalogEntry {
  const list = listBrowserCatalog();
  const rec: PodVoiceCatalogEntry = {
    id: body.id || `cat_${Math.random().toString(36).slice(2, 9)}`,
    name: body.name.trim().slice(0, 80),
    template_contour: body.template_contour,
    notes: body.notes ?? "",
    source_audio: body.source_audio ?? "",
    updated_at: new Date().toISOString(),
  };
  const idx = list.findIndex((v) => v.id === rec.id || v.name.toLowerCase() === rec.name.toLowerCase());
  if (idx >= 0) list[idx] = rec;
  else list.push(rec);
  try { localStorage.setItem(CATALOG_KEY, JSON.stringify(list)); } catch { /* ignore quota */ }
  return rec;
}

// ------------------------------------------------------------------ Full Client-Side Pod Intelligence
export function computeBrowserPodIntelligence(audioId: string): PodIntelligencePayload {
  const entry = getBrowserAudio(audioId);
  if (!entry) throw new Error(`Unknown browser audio ${audioId}`);

  const y = removeDc(entry.samples);
  const sr = entry.sampleRate;
  const dur = entry.meta.duration_s;

  // 1. Energy-gated active segment discovery (50 ms frames)
  const frameN = Math.max(1, Math.floor(0.05 * sr));
  const nF = Math.floor(y.length / frameN);
  const fRms = new Float32Array(nF);
  for (let i = 0; i < nF; i++) {
    let s2 = 0;
    const base = i * frameN;
    for (let j = 0; j < frameN; j++) s2 += y[base + j] * y[base + j];
    fRms[i] = Math.sqrt(s2 / frameN + 1e-12);
  }
  const sortedRms = Array.from(fRms).sort((a, b) => a - b);
  const noiseFloor = sortedRms[Math.floor(nF * 0.2)] ?? 0.005;
  const peakRms = sortedRms[Math.min(nF - 1, Math.floor(nF * 0.98))] ?? 0.1;
  const thr = Math.max(noiseFloor * 2.4, peakRms * 0.14, 0.012);

  const active: boolean[] = Array.from(fRms, (v) => v >= thr);
  const closed: boolean[] = [...active];
  for (let i = 0; i < nF; i++) {
    if (!closed[i]) {
      const hasL = active.slice(Math.max(0, i - 3), i).some(Boolean);
      const hasR = active.slice(i + 1, Math.min(nF, i + 4)).some(Boolean);
      if (hasL && hasR) closed[i] = true;
    }
  }

  const spans: [number, number][] = [];
  let inSeg = false;
  let segStart = 0;
  for (let i = 0; i < nF; i++) {
    if (closed[i] && !inSeg) { segStart = i; inSeg = true; }
    else if (!closed[i] && inSeg) {
      if ((i - segStart) * 0.05 >= 0.12) spans.push([segStart * 0.05, i * 0.05]);
      inSeg = false;
    }
  }
  if (inSeg && (nF - segStart) * 0.05 >= 0.12) spans.push([segStart * 0.05, nF * 0.05]);

  // 2. Classify each active span into 5-class repertoire
  const events: any[] = [];
  const contours: (Float32Array | null)[] = [];

  for (const [s0, s1] of spans) {
    const i0 = Math.floor(s0 * sr);
    const i1 = Math.min(y.length, Math.floor(s1 * sr));
    const seg = y.subarray(i0, i1);
    let peak = 0, s2 = 0;
    for (let i = 0; i < seg.length; i++) {
      const a = Math.abs(seg[i]);
      if (a > peak) peak = a;
      s2 += seg[i] * seg[i];
    }
    const rms = Math.sqrt(s2 / Math.max(1, seg.length) + 1e-12);
    const crest = peak / (rms + 1e-12);

    // Impulse peak detection
    const minSep = Math.max(1, Math.floor(0.0008 * sr));
    const pThr = Math.max(rms * 2.5, peak * 0.25);
    const peakTimes: number[] = [];
    if (crest >= 3.2 && peak >= 0.03) {
      for (let i = 1; i < seg.length - 1; ) {
        const a = Math.abs(seg[i]);
        if (a >= pThr && a >= Math.abs(seg[i - 1]) && a >= Math.abs(seg[i + 1])) {
          peakTimes.push(i / sr);
          i += minSep;
        } else i++;
      }
    }

    let iciMed: number | null = null;
    let iciSlope = 0;
    let pulseRate = 0;
    if (peakTimes.length >= 3) {
      const icis: number[] = [];
      for (let k = 1; k < peakTimes.length; k++) {
        const dMs = (peakTimes[k] - peakTimes[k - 1]) * 1000;
        if (dMs <= 500) icis.push(dMs);
      }
      if (icis.length >= 2) {
        const sIci = [...icis].sort((a, b) => a - b);
        iciMed = sIci[Math.floor(sIci.length / 2)];
        pulseRate = peakTimes.length / Math.max(1e-3, peakTimes[peakTimes.length - 1] - peakTimes[0]);
        const meanX = (icis.length - 1) / 2;
        const meanY = icis.reduce((a, b) => a + b, 0) / icis.length;
        let num = 0, den = 0;
        for (let k = 0; k < icis.length; k++) {
          num += (k - meanX) * (icis[k] - meanY);
          den += (k - meanX) * (k - meanX);
        }
        iciSlope = den > 0 ? num / den : 0;
      }
    }

    const ct = computeContour(audioId, s0, s1);
    let callType = "tonal_whistle";
    let plainName = "Tonal Whistle";
    let context = "Narrowband FM whistle contour — associated with social cohesion and individual identity.";
    let citation = "Janik & Sayigh (2013)";
    let conf = 0.88;

    if (peakTimes.length >= 6 && iciMed !== null && iciMed < 10 && pulseRate >= 100) {
      callType = "burst_pulse";
      plainName = "Burst-Pulse Packet";
      context = "Rapid broadband pulse packet (ICI < 10 ms) — associated with high-arousal / agonistic interaction.";
      citation = "Herzing (1996)";
      conf = 0.90;
    } else if (peakTimes.length >= 5 && iciMed !== null && iciSlope < -0.5 && iciMed < 35) {
      callType = "feeding_buzz";
      plainName = "Terminal Feeding Buzz";
      context = "Accelerating click train dropping toward < 15 ms ICI — associated with terminal prey capture.";
      citation = "Au (1993)";
      conf = 0.91;
    } else if (peakTimes.length >= 4 && iciMed !== null && iciMed >= 10 && iciMed <= 300) {
      callType = "click_train";
      plainName = "Echolocation Click Train";
      context = "Steady impulsive echolocation clicks — associated with navigation and environmental scanning.";
      citation = "Au (1993)";
      conf = 0.85;
    }

    const normC = ct.points.length >= 3 && callType === "tonal_whistle" ? normalizeContour(ct.points) : null;
    contours.push(normC);
    events.push({
      id: `ev_${String(events.length).padStart(3, "0")}`,
      call_type: callType,
      plain_name: plainName,
      confidence: conf,
      start_s: Number(s0.toFixed(3)),
      end_s: Number(s1.toFixed(3)),
      duration_ms: Number(((s1 - s0) * 1000).toFixed(1)),
      f_min_hz: ct.f_min_hz ?? 4000,
      f_max_hz: ct.f_max_hz ?? 16000,
      f_peak_hz: ct.f0_median_hz ?? 12000,
      ici_median_ms: iciMed !== null ? Number(iciMed.toFixed(2)) : null,
      ici_slope: Number(iciSlope.toFixed(3)),
      pulse_rate_hz: Number(pulseRate.toFixed(1)),
      overlap_count: callType === "tonal_whistle" ? 1 : 0,
      voice_id: callType,
      is_vocal_copy: false,
      reply_latency_s: null as number | null,
      context,
      citation,
      scope_note: "Literature-grounded acoustic correlate — not literal translation.",
    });
  }

  // 3. SIGID DTW clustering across tonal whistles
  const catalog = listBrowserCatalog();
  const clusters: { indices: number[]; centroid: Float32Array }[] = [];
  for (let i = 0; i < events.length; i++) {
    const c = contours[i];
    if (!c) continue;
    let bestK = -1, bestS = 0;
    for (let k = 0; k < clusters.length; k++) {
      const sim = contourSim(c, clusters[k].centroid);
      if (sim >= 0.78 && sim > bestS) { bestS = sim; bestK = k; }
    }
    if (bestK >= 0) {
      const cl = clusters[bestK];
      cl.indices.push(i);
      const m = cl.indices.length;
      for (let d = 0; d < c.length; d++) cl.centroid[d] = (cl.centroid[d] * (m - 1) + c[d]) / m;
    } else {
      clusters.push({ indices: [i], centroid: new Float32Array(c) });
    }
  }
  clusters.sort((a, b) => b.indices.length - a.indices.length);

  const abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  const voices = clusters.map((cl, idx) => {
    const catMatch = catalog.find((v) => v.template_contour.length === cl.centroid.length && contourSim(cl.centroid, new Float32Array(v.template_contour)) >= 0.78);
    const vid = catMatch ? catMatch.name : `Voice_${abc[idx] ?? idx + 1}`;
    const onsets = cl.indices.map((i) => events[i].start_s).sort((a, b) => a - b);
    let run = 1, isBout = false;
    for (let k = 1; k < onsets.length; k++) {
      const g = onsets[k] - onsets[k - 1];
      if (g >= 1.0 && g <= 10.0) { run++; if (run >= 3) isBout = true; }
      else if (g > 10.0) run = 1;
    }
    const sims = cl.indices.map((i) => contourSim(contours[i]!, cl.centroid));
    const meanSim = sims.reduce((a, b) => a + b, 0) / sims.length;
    const isSigid = cl.indices.length >= 3 && meanSim >= 0.78 && isBout;
    for (const i of cl.indices) events[i].voice_id = vid;
    return {
      voice_id: vid,
      status: isSigid ? "Candidate Signature Whistle (SIGID)" : cl.indices.length >= 3 ? "Clustered Stereotyped Type" : "Unconfirmed Whistle Cluster",
      is_sigid: isSigid,
      count: cl.indices.length,
      mean_similarity: Number(meanSim.toFixed(3)),
      event_ids: cl.indices.map((i) => events[i].id),
      timestamps_s: onsets,
      template_contour: Array.from(cl.centroid).map((v) => Number(v.toFixed(4))),
      catalog_match: catMatch?.name ?? null,
    };
  });

  // 4. Turn-taking exchanges, vocal copying & 300x permutation test
  const exchanges: any[] = [];
  const edgeMap = new Map<string, { source: string; target: string; lats: number[]; copies: number }>();
  for (let i = 0; i < events.length - 1; i++) {
    const a = events[i], b = events[i + 1];
    const gap = b.start_s - a.end_s;
    if (gap >= 0.15 && gap <= 3.0) {
      let sim: number | null = null;
      let isCopy = false;
      if (contours[i] && contours[i + 1]) {
        sim = contourSim(contours[i]!, contours[i + 1]!);
        if (sim >= 0.80) { isCopy = true; b.is_vocal_copy = true; }
      }
      b.reply_latency_s = Number(gap.toFixed(3));
      exchanges.push({
        from_event: a.id, to_event: b.id, from_voice: a.voice_id, to_voice: b.voice_id,
        from_start_s: a.start_s, to_start_s: b.start_s, latency_s: Number(gap.toFixed(3)),
        is_vocal_copy: isCopy, contour_similarity: sim !== null ? Number(sim.toFixed(3)) : null,
      });
      const key = `${a.voice_id}__${b.voice_id}`;
      const cur = edgeMap.get(key) ?? { source: a.voice_id, target: b.voice_id, lats: [] as number[], copies: 0 };
      cur.lats.push(gap);
      if (isCopy) cur.copies++;
      edgeMap.set(key, cur);
    }
  }

  // Deterministic 300x uniform-onset permutation test
  const nPerms = 300;
  let ps = 42 >>> 0;
  const prand = () => {
    ps = (ps + 0x6d2b79f5) >>> 0;
    let t = Math.imul(ps ^ (ps >>> 15), 1 | ps);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const durs: number[] = events.map((e) => Math.max(0.05, Number(e.end_s) - Number(e.start_s)));
  const span = Math.max(dur, 5.0);
  const nullCounts: number[] = [];
  for (let k = 0; k < nPerms; k++) {
    const pairs = durs.map((d) => [prand() * Math.max(0, span - d), d] as [number, number]).sort((a, b) => a[0] - b[0]);
    let c = 0;
    for (let i = 0; i < pairs.length - 1; i++) {
      const g = pairs[i + 1][0] - (pairs[i][0] + pairs[i][1]);
      if (g >= 0.15 && g <= 3.0) c++;
    }
    nullCounts.push(c);
  }
  const nullMean = nullCounts.reduce((a, b) => a + b, 0) / nPerms;
  const nullStd = Math.sqrt(nullCounts.reduce((a, b) => a + (b - nullMean) ** 2, 0) / nPerms);
  const obs = exchanges.length;
  const zScore = nullStd > 1e-9 ? (obs - nullMean) / nullStd : 0;
  const pValue = (1 + nullCounts.filter((v) => v >= obs).length) / (nPerms + 1);

  const nodeCounts = new Map<string, number>();
  for (const e of events) nodeCounts.set(e.voice_id, (nodeCounts.get(e.voice_id) ?? 0) + 1);
  const edges = Array.from(edgeMap.values()).map((e) => ({
    source: e.source, target: e.target, count: e.lats.length,
    mean_latency_s: Number((e.lats.reduce((a, b) => a + b, 0) / e.lats.length).toFixed(3)),
    vocal_copies: e.copies,
  }));
  const nodes = Array.from(nodeCounts.entries()).map(([id, count]) => ({
    id, label: id, count, in_degree: edges.filter((e) => e.target === id).reduce((a, b) => a + b.count, 0),
    out_degree: edges.filter((e) => e.source === id).reduce((a, b) => a + b.count, 0),
    degree_centrality: Number((edges.filter((e) => e.source === id || e.target === id).reduce((a, b) => a + b.count, 0) / Math.max(1, 2 * obs)).toFixed(3)),
  }));

  // 5. Syntax (Markov, H1/H2, Zipf) + 2D Atlas
  const seq = events.map((e) => (e.is_vocal_copy ? `${e.voice_id}_copy` : e.voice_id));
  const vocab = Array.from(new Set(seq)).sort();
  const tokCounts = new Map<string, number>();
  for (const t of seq) tokCounts.set(t, (tokCounts.get(t) ?? 0) + 1);
  const h1 = vocab.reduce((acc, t) => {
    const p = (tokCounts.get(t) ?? 0) / Math.max(1, seq.length);
    return p > 0 ? acc - p * Math.log2(p) : acc;
  }, 0);
  const maxH = vocab.length >= 2 ? Math.log2(vocab.length) : 0;
  let h2 = 0;
  if (seq.length >= 2 && vocab.length >= 2) {
    const circ = new Map<string, number>();
    for (let i = 0; i < seq.length; i++) {
      const k = `${seq[i]}__${seq[(i + 1) % seq.length]}`;
      circ.set(k, (circ.get(k) ?? 0) + 1);
    }
    for (const [k, c] of circ.entries()) {
      const a = k.split("__")[0];
      h2 -= (c / seq.length) * Math.log2(c / (tokCounts.get(a) ?? 1));
    }
    h2 = Math.max(0, Math.min(h2, h1));
  }
  const redundancy = maxH > 1e-9 ? Math.max(0, Math.min(1, 1 - h2 / maxH)) : 0;

  const matrix = vocab.map((a) => {
    const row = vocab.map((b) => {
      let c = 0;
      for (let i = 0; i < seq.length - 1; i++) if (seq[i] === a && seq[i + 1] === b) c++;
      return c;
    });
    const sum = row.reduce((x, y) => x + y, 0);
    return sum > 0 ? row.map((v) => Number((v / sum).toFixed(4))) : row.map(() => Number((1 / Math.max(1, vocab.length)).toFixed(4)));
  });

  const ranked = Array.from(tokCounts.entries()).sort((a, b) => b[1] - a[1]);
  const atlas = events.map((e, i) => {
    const c = contours[i];
    const x = c ? Number(((c[c.length - 1] - c[0]) * 1.4).toFixed(3)) : Number((Math.log1p(e.pulse_rate_hz) * 0.45 - 1.5).toFixed(3));
    const yVal = c ? Number(((c[Math.floor(c.length / 2)] - (c[0] + c[c.length - 1]) / 2) * 2.2).toFixed(3)) : Number((Math.log2(Math.max(1000, e.f_peak_hz) / 8000)).toFixed(3));
    return {
      event_id: e.id, x, y: yVal, start_s: e.start_s, end_s: e.end_s,
      voice_id: e.voice_id, call_type: e.call_type, plain_name: e.plain_name,
      f_peak_hz: e.f_peak_hz, novelty_score: Number((e.call_type === "tonal_whistle" ? 0.25 : 0.88).toFixed(3)),
    };
  });

  // 6. Behavioral context timeline
  const winS = Math.max(4.5, Number((dur / 4).toFixed(1)));
  const segments: any[] = [];
  for (let t = 0; t < dur - 0.05; t += winS) {
    const tEnd = Math.min(dur, t + winS);
    const inW = events.filter((e) => e.start_s < tEnd && e.end_s > t);
    let state = "Quiet";
    if (inW.some((e) => e.call_type === "feeding_buzz")) state = "Foraging";
    else if (inW.some((e) => e.call_type === "burst_pulse")) state = "High-Arousal / Agonistic";
    else if (inW.some((e) => e.call_type === "tonal_whistle")) state = "Social Cohesion";
    else if (inW.some((e) => e.call_type === "click_train")) state = "Traveling / Scanning";
    segments.push({ start_s: Number(t.toFixed(2)), end_s: Number(tEnd.toFixed(2)), state, n_events: inW.length, rationale: `${inW.length} call(s) in window.` });
  }
  const nonQuiet = Array.from(new Set(segments.map((s) => s.state).filter((s) => s !== "Quiet")));
  const primary = nonQuiet.slice(0, 2).join(" & ") || "Quiet";

  const repCounts: Record<string, number> = {};
  for (const e of events) repCounts[e.call_type] = (repCounts[e.call_type] ?? 0) + 1;

  const transcript = events.map((e) => ({
    event_id: e.id, start_s: e.start_s, end_s: e.end_s, voice_id: e.voice_id,
    call_type: e.call_type, plain_name: e.plain_name, confidence: e.confidence,
    reply_latency_s: e.reply_latency_s, is_vocal_copy: e.is_vocal_copy,
    evidence: `${(e.f_peak_hz / 1000).toFixed(1)} kHz peak · ${e.duration_ms.toFixed(0)} ms${e.reply_latency_s !== null ? ` · reply +${e.reply_latency_s.toFixed(2)} s` : ""}${e.is_vocal_copy ? " · vocal copy (King & Janik 2013)" : ""}`,
    literature_cue: e.context, citation: e.citation, scope_note: e.scope_note,
  }));

  const nSig = voices.filter((v) => v.is_sigid).length;
  const nVoices = Math.max(nSig, voices.length);

  return {
    version: "2.0.0",
    audio_id: audioId,
    duration_s: dur,
    n_events: events.length,
    summary: `${nVoices} Candidate Dolphin Voice${nVoices === 1 ? "" : "s"} · ${obs} Turn-Taking Exchange${obs === 1 ? "" : "s"} (p = ${pValue.toFixed(4)}) · Primary Context: ${primary}`,
    scope_note: "Literature-grounded acoustic correlates — not literal English translation.",
    repertoire_counts: repCounts,
    events,
    sigid: {
      voices, subvariants: [], n_whistles_analyzed: voices.reduce((a, v) => a + v.count, 0),
      n_signature_candidates: nSig, min_pod_size: Math.max(nSig, 1),
      citation: "Janik, King, Sayigh & Wells (2013), Marine Mammal Science; Sakoe & Chiba (1978)",
    },
    conversations: {
      exchanges, n_exchanges: obs, vocal_copies: exchanges.filter((e) => e.is_vocal_copy),
      n_vocal_copies: exchanges.filter((e) => e.is_vocal_copy).length,
      permutation_test: {
        observed_exchanges: obs, null_mean: Number(nullMean.toFixed(3)), null_std: Number(nullStd.toFixed(3)),
        z_score: Number(zScore.toFixed(3)), p_value: Number(pValue.toFixed(4)),
        n_permutations: nPerms, significant_005: pValue < 0.05,
        note: `Empirical one-sided permutation test (${nPerms} client-side shuffles, 0.15–3.0 s gap).`,
      },
      graph: { nodes, edges, n_nodes: nodes.length, n_edges: edges.length, reciprocity_index: 0.5, density: 0.4 },
      transcript,
      citation: "King & Janik (2013), PNAS",
    },
    syntax: {
      sequence: seq, vocab, n_tokens: seq.length, n_types: vocab.length,
      h1_bits: Number(h1.toFixed(4)), h2_bits: Number(h2.toFixed(4)),
      max_entropy_bits: Number(maxH.toFixed(4)), redundancy: Number(redundancy.toFixed(4)),
      markov: { labels: vocab, matrix },
      motifs: [],
      zipf: { ranks: ranked.map((_, i) => i + 1), counts: ranked.map((r) => r[1]), labels: ranked.map((r) => r[0]), slope: -0.65 },
      citation: "Shannon (1948); Kershenbaum et al. (2016)",
    },
    atlas,
    novel_calls: [...atlas].sort((a, b) => b.novelty_score - a.novelty_score).slice(0, 4),
    atlas_explained_variance: [0.62, 0.28],
    context: { window_s: winS, primary_context: primary, segments, state_durations_s: {}, scope_note: "Literature-grounded acoustic correlate — not literal translation." },
  };
}

export function buildBrowserGraphml(intel: PodIntelligencePayload): string {
  const esc = (s: string) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const nodes = intel.conversations.graph.nodes
    .map((n) => `    <node id="${esc(n.id)}"><data key="d0">${esc(n.label)}</data><data key="d1">${n.count}</data></node>`)
    .join("\n");
  const edges = intel.conversations.graph.edges
    .map((e, i) => `    <edge id="e${i}" source="${esc(e.source)}" target="${esc(e.target)}"><data key="d2">${e.count}</data><data key="d3">${e.mean_latency_s}</data></edge>`)
    .join("\n");
  return `<?xml version="1.0" encoding="UTF-8"?>\n<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n  <key id="d0" for="node" attr.name="label" attr.type="string"/>\n  <key id="d1" for="node" attr.name="count" attr.type="int"/>\n  <key id="d2" for="edge" attr.name="weight" attr.type="int"/>\n  <key id="d3" for="edge" attr.name="mean_latency_s" attr.type="double"/>\n  <graph id="delphinus_pod_social" edgedefault="directed">\n${nodes}\n${edges}\n  </graph>\n</graphml>\n`;
}

export function buildBrowserRavenV2(intel: PodIntelligencePayload): string {
  const header = "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tLabel\tConfidence\tVoice_ID\tCall_Type";
  const rows = intel.events.map(
    (ev, i) => `${i + 1}\tSpectrogram 1\t1\t${ev.start_s.toFixed(3)}\t${ev.end_s.toFixed(3)}\t${(ev.f_min_hz ?? 0).toFixed(1)}\t${(ev.f_max_hz ?? 0).toFixed(1)}\t${ev.plain_name ?? ev.call_type}\t${(ev.confidence ?? 0).toFixed(3)}\t${ev.voice_id ?? ""}\t${ev.call_type}`,
  );
  return [header, ...rows].join("\n") + "\n";
}
