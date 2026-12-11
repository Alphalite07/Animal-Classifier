import { useEffect, useRef, useState } from "react";
import { fmtTime } from "../api";

// Self-contained Web Audio player: Canvas waveform, scrub playhead,
// 0.25x/0.5x/1x time-expansion. src is a short windowed clip (never the
// whole file), so playback follows the spectrogram window exactly.
interface Props {
  src: string | null;
  label?: string;
  onReady?: (ctx: { duration: number }) => void;
}

export default function WaveformPlayer({ src, label }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const bufRef = useRef<AudioBuffer | null>(null);
  const srcNodeRef = useRef<AudioBufferSourceNode | null>(null);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(1);
  const [pos, setPos] = useState(0);
  const [durState, setDurState] = useState(0);
  const startedAt = useRef(0);
  const offset = useRef(0);
  const raf = useRef(0);

  const draw = (p: number) => {
    const cv = canvasRef.current, buf = bufRef.current;
    if (!cv) return;
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = 52;
    if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
    const g = cv.getContext("2d");
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    if (!buf) return;
    const data = buf.getChannelData(0);
    const step = Math.max(1, Math.floor(data.length / W));
    g.strokeStyle = "#3F3F46"; g.lineWidth = 1; g.beginPath();
    for (let x = 0; x < W; x++) {
      const i0 = Math.floor(x * step);
      let mn = 1, mx = -1;
      for (let j = 0; j < step; j += Math.max(1, Math.floor(step / 8))) {
        const v = data[i0 + j] || 0;
        if (v < mn) mn = v; if (v > mx) mx = v;
      }
      const mid = H / 2, amp = H * 0.46;
      g.moveTo(x + 0.5, mid - mx * amp);
      g.lineTo(x + 0.5, mid - mn * amp + 0.5);
    }
    g.stroke();
    const dur = buf.duration;
    if (dur > 0) {
      const px = (p / dur) * W;
      g.strokeStyle = "#F4F4F5"; g.lineWidth = 1;
      g.beginPath(); g.moveTo(px, 2); g.lineTo(px, H - 2); g.stroke();
      g.fillStyle = "#F4F4F5";
      g.beginPath(); g.arc(px, 3, 2.5, 0, 7); g.fill();
    }
  };

  const position = () => {
    const ctx = ctxRef.current;
    if (!playing || !ctx) return offset.current;
    return offset.current + (ctx.currentTime - startedAt.current) * rate;
  };

  const stopNode = () => {
    if (srcNodeRef.current) {
      try { srcNodeRef.current.onended = null; srcNodeRef.current.stop(); } catch { /* noop */ }
      srcNodeRef.current = null;
    }
  };

  const play = (r = rate) => {
    const ctx = ctxRef.current, buf = bufRef.current;
    if (!ctx || !buf) return;
    stopNode();
    const node = ctx.createBufferSource();
    node.buffer = buf; node.playbackRate.value = r;
    node.connect(ctx.destination);
    let remain = buf.duration - offset.current;
    if (remain <= 0.01) { offset.current = 0; remain = buf.duration; }
    node.onended = () => { setPlaying(false); offset.current = 0; setPos(0); draw(0); };
    node.start(0, offset.current, remain);
    srcNodeRef.current = node;
    startedAt.current = ctx.currentTime;
    setPlaying(true);
  };

  const pause = () => {
    offset.current = position();
    stopNode();
    setPlaying(false);
    draw(offset.current);
  };

  useEffect(() => {
    if (!src) { bufRef.current = null; setPos(0); offset.current = 0; return; }
    let cancelled = false;
    (async () => {
      try {
        if (!ctxRef.current) ctxRef.current = new AudioContext();
        const ctx = ctxRef.current;
        const ab = await (await fetch(src)).arrayBuffer();
        const buf = await ctx.decodeAudioData(ab);
        if (cancelled) return;
        bufRef.current = buf;
        setDurState(buf.duration);
        offset.current = 0; setPos(0); setPlaying(false);
        draw(0);
      } catch { /* clip not ready */ }
    })();
    return () => { cancelled = true; stopNode(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src]);

  useEffect(() => {
    const loop = () => {
      if (playing) { const p = position(); setPos(p); draw(p); }
      raf.current = requestAnimationFrame(loop);
    };
    raf.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, rate]);

  const setSpeed = (r: number) => {
    if (playing) offset.current = position();
    setRate(r);
    if (playing) play(r);
    else draw(offset.current);
  };

  const dur = durState;

  return (
    <div className="flex items-center gap-4 py-2" data-testid="waveform-player">
      <button
        className="flex h-9 w-9 flex-none items-center justify-center rounded-full border border-hairline text-[12px] hover:border-secondary"
        onClick={() => (playing ? pause() : play())}
        aria-label={playing ? "Pause" : "Play"}
      >
        {playing ? "❚❚" : "▶"}
      </button>
      <canvas
        ref={canvasRef}
        style={{ height: 52, flex: 1, cursor: "pointer" }}
        onClick={(e) => {
          const cv = canvasRef.current, buf = bufRef.current;
          if (!cv || !buf) return;
          const r = cv.getBoundingClientRect();
          offset.current = ((e.clientX - r.left) / r.width) * buf.duration;
          if (playing) play(); else { setPos(offset.current); draw(offset.current); }
        }}
      />
      <span className="mono min-w-[118px] text-right text-[11px] text-secondary">
        {fmtTime(pos)} / {fmtTime(dur)}
      </span>
      <div className="flex flex-none gap-1.5">
        {[0.25, 0.5, 1].map((r) => (
          <button key={r} className={`pill ${rate === r ? "on" : ""}`} onClick={() => setSpeed(r)}>
            {r}×
          </button>
        ))}
      </div>
      {label ? <span className="note hidden lg:inline">{label}</span> : null}
    </div>
  );
}
