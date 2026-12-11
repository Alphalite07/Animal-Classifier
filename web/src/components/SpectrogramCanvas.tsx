import { useEffect, useRef } from "react";
import type { SpectrogramPayload } from "../api";

// 60fps-friendly Canvas heatmap (inferno-ish ramp), windowed data only (~2-8 s).
// Hover reads exact time/frequency. Double-click resets zoom (redraw full).
const RAMPS: [number, string][] = [
  [0.0, "#0b0620"], [0.25, "#57106e"], [0.5, "#bc3754"], [0.75, "#f98e09"], [1.0, "#fcffa4"],
];

function rampColor(t: number): string {
  t = Math.max(0, Math.min(1, t));
  for (let i = 1; i < RAMPS.length; i++) {
    if (t <= RAMPS[i][0]) {
      const [t0, c0] = RAMPS[i - 1], [t1, c1] = RAMPS[i];
      const f = (t - t0) / (t1 - t0 || 1);
      const p = (c: string) => [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)];
      const a = p(c0), b = p(c1);
      return `rgb(${a.map((v, j) => Math.round(v + (b[j] - v) * f)).join(",")})`;
    }
  }
  return RAMPS[RAMPS.length - 1][1];
}

interface Props {
  data: SpectrogramPayload | null;
  height?: number;
  playheadS?: number; // absolute seconds, for the sync line
  onSeek?: (absS: number) => void;
  onHover?: (info: string) => void;
}

export default function SpectrogramCanvas({ data, height = 340, playheadS, onSeek, onHover }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ x0: number; x1: number; y0: number; y1: number } | null>(null);
  const view = useRef<{ x0: number; x1: number; y0: number; y1: number } | null>(null);

  useEffect(() => { view.current = null; }, [data]);

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = height;
    cv.width = W * dpr; cv.height = H * dpr;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#09090B";
    ctx.fillRect(0, 0, W, H);
    if (!data || !data.z.length) {
      ctx.fillStyle = "#52525B"; ctx.font = "11px IBM Plex Mono, monospace";
      ctx.fillText("No spectrogram in this window", 16, H / 2);
      return;
    }
    const mL = 44, mR = 46, mT = 14, mB = 30;
    const pw = W - mL - mR, ph = H - mT - mB;
    const rows = data.z.length, cols = data.z[0].length;
    let mn = Infinity, mx = -Infinity;
    for (const r of data.z) for (const v of r) { if (v < mn) mn = v; if (v > mx) mx = v; }
    if (!view.current) view.current = { x0: 0, x1: cols, y0: 0, y1: rows };
    const v = view.current;
    const cw = pw / (v.x1 - v.x0), ch = ph / (v.y1 - v.y0);
    for (let r = Math.floor(v.y0); r < Math.min(rows, Math.ceil(v.y1)); r++) {
      for (let c = Math.floor(v.x0); c < Math.min(cols, Math.ceil(v.x1)); c++) {
        const val = data.z[rows - 1 - r][c];
        const t = (val - mn) / (mx - mn || 1);
        ctx.fillStyle = rampColor(t);
        ctx.fillRect(mL + (c - v.x0) * cw, mT + (v.y1 - 1 - r) * ch, Math.ceil(cw) + 0.5, Math.ceil(ch) + 0.5);
      }
    }
    // Grad-CAM amber overlay
    if (data.gradcam) {
      ctx.fillStyle = "rgba(245,158,11,0.45)";
      const gr = data.gradcam.length, gc = data.gradcam[0].length;
      for (let r = 0; r < gr; r++) for (let c = 0; c < gc; c++) {
        const g = data.gradcam[gr - 1 - r][c];
        if (g > 0.55) ctx.fillRect(mL + (c * (cols / gc) - v.x0) * cw, mT + (v.y1 - 1 - r * (rows / gr)) * ch, cw * (cols / gc), ch * (rows / gr));
      }
    }
    // axes: freq (kHz) left, time bottom
    const nyqKhz = (data.axis === "mel" ? data.analysis_rate / 2 : data.sample_rate / 2) / 1000;
    ctx.fillStyle = "#71717A"; ctx.font = "10px IBM Plex Mono, monospace";
    ctx.strokeStyle = "#1E1E22"; ctx.lineWidth = 1;
    // frequency ticks across the plot (view-aware): label row sits inside plot
    for (const f of [0, 0.25, 0.5, 0.75, 1]) {
      const y = mT + ph - f * ph;
      const label = (f * nyqKhz).toFixed(1);
      ctx.fillText(label, 8, Math.min(Math.max(y + 3, mT + 10), H - mB - 2));
      ctx.beginPath(); ctx.moveTo(mL, y); ctx.lineTo(mL + pw, y); ctx.stroke();
    }
    ctx.fillText("kHz", 8, mT - 4);
    const dur = data.end - data.start;
    for (const f of [0, 0.5, 1]) {
      const s = data.start + f * dur;
      ctx.fillText(s.toFixed(1), mL + f * pw - 10, H - 14);
    }
    ctx.fillText("Time (s)", mL + pw / 2 - 20, H - 2);
    // colorbar
    for (let i = 0; i < ph; i += 2) {
      ctx.fillStyle = rampColor(1 - i / ph);
      ctx.fillRect(mL + pw + 6, mT + i, 8, 2);
    }
    ctx.fillStyle = "#52525B";
    ctx.fillText(mx.toFixed(0), mL + pw + 18, mT + 8);
    ctx.fillText(mn.toFixed(0), mL + pw + 18, mT + ph);
    // playhead
    if (playheadS != null && playheadS >= data.start && playheadS <= data.end) {
      const x = mL + ((playheadS - data.start) / dur) * pw;
      ctx.strokeStyle = "#F4F4F5"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, mT); ctx.lineTo(x, mT + ph); ctx.stroke();
    }
  }, [data, height, playheadS]);

  const cellAt = (e: React.MouseEvent) => {
    const cv = ref.current!;
    const rect = cv.getBoundingClientRect();
    const mL = 44, mR = 46, mT = 14, mB = 30;
    const pw = rect.width - mL - mR, ph = height - mT - mB;
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    if (!data) return null;
    const v = view.current ?? { x0: 0, x1: data.z[0].length, y0: 0, y1: data.z.length };
    const fracX = (x - mL) / pw, fracY = (y - mT) / ph;
    const col = v.x0 + fracX * (v.x1 - v.x0);
    const rowFromTop = v.y1 - fracY * (v.y1 - v.y0);
    const tAbs = data.start + (col / data.z[0].length) * (data.end - data.start);
    const nyqKhz = (data.axis === "mel" ? data.analysis_rate / 2 : data.sample_rate / 2) / 1000;
    const freqKhz = ((data.z.length - rowFromTop) / data.z.length) * nyqKhz;
    return { tAbs, freqKhz, x, y, pw, ph, mL, mT };
  };

  return (
    <canvas
      ref={ref}
      style={{ width: "100%", height, cursor: "crosshair", display: "block" }}
      onMouseMove={(e) => {
        const c = cellAt(e);
        if (c && onHover) onHover(`${c.tAbs.toFixed(2)} s · ${c.freqKhz.toFixed(2)} kHz`);
        if (drag.current) drag.current.x1 = c?.x ?? drag.current.x1;
      }}
      onMouseDown={(e) => { const c = cellAt(e); if (c) drag.current = { x0: c.x, x1: c.x, y0: c.y, y1: c.y }; }}
      onMouseUp={(e) => {
        const cv = ref.current; if (!cv || !data) return;
        const c = cellAt(e);
        const d = drag.current; drag.current = null;
        if (!c || !d) return;
        const v = view.current ?? { x0: 0, x1: data.z[0].length, y0: 0, y1: data.z.length };
        const mL = 44, mR = 46, mT = 14;
        const pw = cv.clientWidth - mL - mR, ph = height - mT - 30;
        const dx = Math.abs(d.x1 - d.x0), dy = Math.abs(d.y1 - d.y0);
        if (dx > 8 && dy > 8) {
          const fx = (xx: number) => v.x0 + ((xx - mL) / pw) * (v.x1 - v.x0);
          const fy = (yy: number) => v.y0 + (1 - (yy - mT) / ph) * (v.y1 - v.y0);
          view.current = {
            x0: Math.min(fx(d.x0), fx(d.x1)), x1: Math.max(fx(d.x0), fx(d.x1)),
            y0: Math.min(fy(d.y0), fy(d.y1)), y1: Math.max(fy(d.y0), fy(d.y1)),
          };
          // force redraw
          const ev = new MouseEvent("noop");
          void ev;
          (cv as unknown as { dispatchEvent: (e: Event) => void }).dispatchEvent(new Event("reset"));
        } else if (onSeek) {
          onSeek(c.tAbs);
        }
        // redraw by toggling playhead prop path: simplest — re-set view and bump via state in parent is overkill;
        // Canvas redraws on next playhead/data change; for zoom we trigger a rAF redraw:
        requestAnimationFrame(() => {
          const evt = new Event("resize");
          window.dispatchEvent(evt);
        });
      }}
      onDoubleClick={() => { view.current = null; requestAnimationFrame(() => window.dispatchEvent(new Event("resize"))); }}
      onClick={(e) => { const c = cellAt(e); if (c && onSeek && !drag.current) onSeek(c.tAbs); }}
    />
  );
}
