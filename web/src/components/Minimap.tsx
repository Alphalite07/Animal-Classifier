import { useEffect, useRef } from "react";
import type { DetectedEvent } from "../api";

// Full-recording minimap (~56px): overview waveform + amber detection ticks +
// a draggable/resizable viewport brush. Drag centre = pan across the whole
// recording; drag edges = resize; click anywhere = jump the viewport there.
interface Props {
  overview: number[][];
  events: DetectedEvent[];
  duration: number;
  viewStart: number;
  viewEnd: number;
  playheadS: number;
  onViewport: (start: number, end: number) => void;
  onJump?: (absS: number) => void;
}

export default function Minimap({ overview, events, duration, viewStart, viewEnd, playheadS, onViewport, onJump }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ mode: "pan" | "left" | "right" | "jump"; x0: number; s0: number; e0: number } | null>(null);

  useEffect(() => {
    const cv = ref.current; if (!cv) return;
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = 56;
    cv.width = Math.max(1, W * dpr); cv.height = H * dpr;
    const g = cv.getContext("2d"); if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const n = overview.length || 1;
    const bw = W / n;
    g.strokeStyle = "#3F3F46"; g.lineWidth = 1; g.beginPath();
    overview.forEach(([mn, mx], i) => {
      const mid = H / 2, amp = H * 0.42;
      const x = i * bw;
      g.moveTo(x + 0.5, mid - mx * amp);
      g.lineTo(x + 0.5, mid - mn * amp + 0.5);
    });
    g.stroke();
    // detection ticks (amber)
    g.fillStyle = "#F59E0B";
    for (const e of events) {
      const x = (e.start_s / duration) * W;
      const x1 = (e.end_s / duration) * W;
      g.fillRect(x, 4, Math.max(2, x1 - x), 5);
    }
    // viewport brush
    const bx0 = (viewStart / duration) * W;
    const bx1 = (viewEnd / duration) * W;
    g.fillStyle = "rgba(244,244,245,0.07)";
    g.fillRect(bx0, 0, Math.max(2, bx1 - bx0), H);
    g.strokeStyle = "#F4F4F5"; g.lineWidth = 1;
    g.strokeRect(bx0 + 0.5, 0.5, Math.max(2, bx1 - bx0 - 1), H - 1);
    // edge handles
    g.fillStyle = "#F4F4F5";
    g.fillRect(bx0 - 1.5, H / 2 - 6, 3, 12);
    g.fillRect(bx1 - 1.5, H / 2 - 6, 3, 12);
    // playhead
    const px = (playheadS / duration) * W;
    g.strokeStyle = "#F4F4F5";
    g.beginPath(); g.moveTo(px, 0); g.lineTo(px, H); g.stroke();
  }, [overview, events, duration, viewStart, viewEnd, playheadS]);

  const posToTime = (clientX: number) => {
    const rect = ref.current!.getBoundingClientRect();
    return Math.min(duration, Math.max(0, ((clientX - rect.left) / rect.width) * duration));
  };

  return (
    <canvas
      ref={ref}
      style={{ width: "100%", height: 56, cursor: "ew-resize", display: "block" }}
      onMouseDown={(e) => {
        const rect = ref.current!.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const bx0 = (viewStart / duration) * rect.width;
        const bx1 = (viewEnd / duration) * rect.width;
        const near = 8;
        let mode: "pan" | "left" | "right" | "jump" = "jump";
        if (Math.abs(x - bx0) <= near) mode = "left";
        else if (Math.abs(x - bx1) <= near) mode = "right";
        else if (x > bx0 && x < bx1) mode = "pan";
        drag.current = { mode, x0: x, s0: viewStart, e0: viewEnd };
        if (mode === "jump") {
          const t = posToTime(e.clientX);
          const span = Math.min(viewEnd - viewStart, duration);
          onViewport(Math.max(0, Math.min(t - span / 2, duration - span)), Math.max(0, Math.min(t - span / 2, duration - span)) + span);
          onJump?.(t);
        }
      }}
      onMouseMove={(e) => {
        const d = drag.current; if (!d) return;
        const rect = ref.current!.getBoundingClientRect();
        const dt = ((e.clientX - rect.left - d.x0) / rect.width) * duration;
        const MIN_SPAN = 0.2;
        if (d.mode === "pan") {
          const span = d.e0 - d.s0;
          let s = Math.max(0, Math.min(d.s0 + dt, duration - span));
          onViewport(s, s + span);
        } else if (d.mode === "left") {
          onViewport(Math.max(0, Math.min(d.s0 + dt, d.e0 - MIN_SPAN)), d.e0);
        } else if (d.mode === "right") {
          onViewport(d.s0, Math.min(duration, Math.max(d.s0 + MIN_SPAN, d.e0 + dt)));
        }
      }}
      onMouseUp={() => { drag.current = null; }}
      onMouseLeave={() => { drag.current = null; }}
    />
  );
}
