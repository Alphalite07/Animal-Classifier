import { useEffect, useRef } from "react";
import { fmtClock } from "../api";
import type { DetectedEvent, SpectrogramPayload } from "../api";

// Canvas heatmap (inferno ramp) for the CURRENT viewport window.
// Interactions: drag-box zoom, double-click reset, wheel zoom at cursor,
// click to seek. Parent owns the viewport [start,end) + playhead; event
// markers render along the top edge for detections inside the window.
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
  contour?: [number, number][];
  data: SpectrogramPayload | null;
  height?: number;
  playheadS?: number;
  events?: DetectedEvent[];
  totalDuration?: number;
  stale?: boolean; // previous tile still shown while fresh data loads
  onSeek?: (absS: number) => void;
  onHover?: (info: string) => void;
  onZoomBox?: (startS: number, endS: number) => void;
  onWheelZoom?: (anchorS: number, factor: number) => void;
  onReset?: () => void;
}

export default function SpectrogramCanvas({
  contour, data, height = 380, playheadS, events, totalDuration, stale,
  onSeek, onHover, onZoomBox, onWheelZoom, onReset,
}: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const wheelHandler = useRef(onWheelZoom);
  wheelHandler.current = onWheelZoom;

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const onWheel = (e: WheelEvent) => {
      if (!wheelHandler.current || !data) return;
      e.preventDefault();
      const rect = cv.getBoundingClientRect();
      const mL = 48, mR = 48;
      const pw = rect.width - mL - mR;
      const frac = Math.min(1, Math.max(0, (e.clientX - rect.left - mL) / pw));
      const anchor = data.start_s + frac * (data.end_s - data.start_s);
      wheelHandler.current(anchor, e.deltaY < 0 ? 0.7 : 1.45);
    };
    cv.addEventListener("wheel", onWheel, { passive: false });
    return () => cv.removeEventListener("wheel", onWheel);
  }, [data]);

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = height;
    cv.width = Math.max(1, W * dpr); cv.height = H * dpr;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#09090B";
    ctx.fillRect(0, 0, W, H);
    const z = data ? (data.matrix ?? data.z) : null;
    if (!data || !z?.length || !z[0]?.length) {
      ctx.fillStyle = "#52525B"; ctx.font = "11px IBM Plex Mono, monospace";
      ctx.fillText("No spectrogram in this window", 16, H / 2);
      return;
    }
    const mL = 48, mR = 48, mT = 18, mB = 30;
    const pw = W - mL - mR, ph = H - mT - mB;
    const rows = z.length, cols = z[0].length;
    const span = Math.max(data.end_s - data.start_s, 0.001);
    const total = totalDuration ?? data.total_duration_s ?? data.end_s;
    const mn = data.vmin, mx = data.vmax;
    const cw = pw / cols, ch = ph / rows;
    for (let r = 0; r < rows; r++) {
      const row = z[rows - 1 - r];
      for (let c = 0; c < cols; c++) {
        ctx.fillStyle = rampColor((row[c] - mn) / (mx - mn || 1));
        ctx.fillRect(mL + c * cw, mT + r * ch, Math.ceil(cw) + 0.5, Math.ceil(ch) + 0.5);
      }
    }
    // Grad-CAM amber overlay
    if (data.gradcam) {
      ctx.fillStyle = "rgba(245,158,11,0.45)";
      const gr = data.gradcam.length, gc = data.gradcam[0].length;
      for (let r = 0; r < gr; r++) for (let c = 0; c < gc; c++) {
        if (data.gradcam[gr - 1 - r][c] > 0.55) {
          ctx.fillRect(mL + c * (pw / gc), mT + r * (ph / gr), pw / gc, ph / gr);
        }
      }
    }
    // axes: freq (kHz) left, time bottom — collision-free ticks
    const nyqKhz = (data.axis === "mel" ? data.analysis_rate / 2 : data.sample_rate / 2) / 1000;
    ctx.fillStyle = "#71717A"; ctx.font = "10px IBM Plex Mono, monospace";
    ctx.strokeStyle = "#1E1E22"; ctx.lineWidth = 1;
    ctx.fillText("kHz", 8, mT - 6);
    for (const f of [0, 0.25, 0.5, 0.75, 1]) {
      const y = mT + ph - f * ph;
      ctx.fillText((f * nyqKhz).toFixed(1), 8, Math.min(Math.max(y + 3, mT + 10), H - mB - 2));
      ctx.beginPath(); ctx.moveTo(mL, y); ctx.lineTo(mL + pw, y); ctx.stroke();
    }
    // time ticks: ~6 evenly spaced, adaptive MM:SS / MM:SS.d / HH:MM:SS
    const nTicks = 6;
    for (let i = 0; i <= nTicks; i++) {
      const f = i / nTicks;
      const t = data.start_s + f * span;
      const label = fmtClock(t, span, total);
      const x = mL + f * pw;
      ctx.fillText(label, Math.min(Math.max(x - 18, mL), mL + pw - 38), H - 16);
    }
    ctx.fillText("Time", mL + pw / 2 - 14, H - 2);
    // colorbar
    for (let i = 0; i < ph; i += 2) {
      ctx.fillStyle = rampColor(1 - i / ph);
      ctx.fillRect(mL + pw + 6, mT + i, 8, 2);
    }
    ctx.fillStyle = "#52525B";
    ctx.fillText(mx.toFixed(0), mL + pw + 18, mT + 8);
    ctx.fillText(mn.toFixed(0), mL + pw + 18, mT + ph);
    // event markers along the top edge (detections inside this window)
    if (events) {
      for (const e of events) {
        if (e.end_s < data.start_s || e.start_s > data.end_s) continue;
        const x0 = mL + ((Math.max(e.start_s, data.start_s) - data.start_s) / span) * pw;
        const x1 = mL + ((Math.min(e.end_s, data.end_s) - data.start_s) / span) * pw;
        ctx.fillStyle = "#F59E0B";
        ctx.fillRect(Math.max(x0, mL), mT, Math.max(2, x1 - x0), 4);
        ctx.beginPath(); ctx.arc(Math.max(x0, mL) + 1, mT + 8, 2, 0, 7); ctx.fill();
      }
    }
    // whistle contour (cyan ridge) — mel axis approx: map Hz linearly over Nyquist
    if (contour && contour.length > 1) {
      const nyq = (data.axis === "mel" ? data.analysis_rate / 2 : data.sample_rate / 2);
      ctx.strokeStyle = "#22D3EE"; ctx.lineWidth = 1.6;
      ctx.beginPath();
      let started = false;
      for (const [t, f] of contour) {
        if (t < data.start_s || t > data.end_s) { started = false; continue; }
        const x = mL + ((t - data.start_s) / span) * pw;
        const y = mT + ph - (Math.min(f, nyq) / nyq) * ph;
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    // playhead
    if (playheadS != null && playheadS >= data.start_s && playheadS <= data.end_s) {
      const x = mL + ((playheadS - data.start_s) / span) * pw;
      ctx.strokeStyle = "#F4F4F5"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, mT); ctx.lineTo(x, mT + ph); ctx.stroke();
      ctx.fillStyle = "#F4F4F5";
      ctx.beginPath(); ctx.moveTo(x - 4, mT - 2); ctx.lineTo(x + 4, mT - 2); ctx.lineTo(x, mT + 4); ctx.closePath(); ctx.fill();
    }
    // resolution / stale corner chip
    ctx.font = "9px IBM Plex Mono, monospace";
    const chip = stale ? "updating…" : data.resolution_mode === "overview" ? "OVERVIEW · peak-preserved" : "DETAIL";
    const cw2 = ctx.measureText(chip).width + 12;
    ctx.fillStyle = "rgba(17,17,20,0.85)";
    ctx.fillRect(mL + pw - cw2 - 4, mT + 4, cw2, 16);
    ctx.strokeStyle = "#1E1E22"; ctx.strokeRect(mL + pw - cw2 - 4, mT + 4, cw2, 16);
    ctx.fillStyle = stale ? "#F59E0B" : "#71717A";
    ctx.fillText(chip, mL + pw - cw2 + 2, mT + 15);
    // drag-box preview
    const d = drag.current;
    if (d) {
      ctx.strokeStyle = "#F4F4F5"; ctx.lineWidth = 1;
      ctx.strokeRect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0));
    }
  }, [contour, data, height, playheadS, events, totalDuration, stale]);

  const pxToTime = (clientX: number) => {
    const cv = ref.current!;
    const rect = cv.getBoundingClientRect();
    const mL = 48, mR = 48;
    const pw = rect.width - mL - mR;
    const frac = Math.min(1, Math.max(0, (clientX - rect.left - mL) / pw));
    if (!data) return 0;
    return data.start_s + frac * (data.end_s - data.start_s);
  };

  return (
    <canvas
      ref={ref}
      style={{ width: "100%", height, cursor: "crosshair", display: "block" }}
      onMouseMove={(e) => {
        if (!data) return;
        if (drag.current) {
          drag.current.x1 = e.nativeEvent.offsetX;
          drag.current.y1 = e.nativeEvent.offsetY;
          // lightweight redraw via playhead prop change is enough for the box hint
          return;
        }
        if (onHover) {
          const rect = ref.current!.getBoundingClientRect();
          const mT = 18, mB = 30;
          const fracY = Math.min(1, Math.max(0, (e.clientY - rect.top - mT) / (height - mT - mB)));
          const nyqKhz = (data.axis === "mel" ? data.analysis_rate / 2 : data.sample_rate / 2) / 1000;
          const t = pxToTime(e.clientX);
          const span = data.end_s - data.start_s;
          onHover(`${fmtClock(t, span, totalDuration ?? data.total_duration_s)} · ${((1 - fracY) * nyqKhz).toFixed(2)} kHz`);
        }
      }}
      onMouseDown={(e) => {
        drag.current = { x0: e.nativeEvent.offsetX, y0: e.nativeEvent.offsetY, x1: e.nativeEvent.offsetX, y1: e.nativeEvent.offsetY };
      }}
      onMouseUp={(e) => {
        const d = drag.current; drag.current = null;
        if (!d || !data) return;
        const rect = ref.current!.getBoundingClientRect();
        const width = Math.abs(e.nativeEvent.offsetX - d.x0);
        if (width > 10 && onZoomBox) {
          const t0 = pxToTime(rect.left + Math.min(d.x0, e.nativeEvent.offsetX));
          const t1 = pxToTime(rect.left + Math.max(d.x0, e.nativeEvent.offsetX));
          if (t1 - t0 >= 0.2) onZoomBox(t0, t1);
        } else if (onSeek) {
          onSeek(pxToTime(e.clientX));
        }
      }}
      onDoubleClick={() => onReset?.()}
    />
  );
}
