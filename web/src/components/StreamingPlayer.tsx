import { useCallback, useEffect, useRef, useState } from "react";
import { streamUrl, fmtClock, fmtBytes, IS_STATIC_DEMO } from "../api";
import { getBrowserAudio } from "../demo/browserAudioEngine";

// Continuous streaming player: sequential 30 s chunks from /stream with
// lookahead prefetch, Web Audio scheduling, 5 ms server fades at joins.
// Playback follows the recording's absolute timeline at 1.0x / 0.5x / 0.25x
// (true time-expansion for 0.5x/0.25x), optional server bandpass.
// playheadRef (parent-owned mutable) is advanced every frame so both the
// minimap and spectrogram playheads stay in sync at 60fps without re-renders.
interface Props {
  audioId: string | null;
  duration: number;
  speed: number; // 1 | 0.5 | 0.25
  bpLow?: number;
  bpHigh?: number;
  playheadRef: React.MutableRefObject<number>;
  onPlayhead?: (t: number) => void; // throttled (~8/s) for readouts
  onStopped?: () => void;
  playing: boolean;
  onPlayingChange: (p: boolean) => void;
  seekSignal: { t: number; nonce: number } | null;
}

const CHUNK_S = 30;

interface QueuedChunk {
  buf: AudioBuffer;
  startS: number;     // absolute seconds in the recording
  endS: number;
  dur: number;        // buffer duration (playback seconds)
}

export default function StreamingPlayer({
  audioId, duration, speed, bpLow, bpHigh, playheadRef, onPlayhead, playing, onPlayingChange, seekSignal,
}: Props) {
  const ctxRef = useRef<AudioContext | null>(null);
  const chainRef = useRef<{ src: AudioBufferSourceNode; chunk: QueuedChunk; startedAt: number }[]>([]);
  const buffersRef = useRef<Map<number, AudioBuffer>>(new Map());
  const generationRef = useRef(0);
  const rafRef = useRef(0);
  const lastNotify = useRef(0);
  const [posText, setPosText] = useState("00:00.0 / 00:00.0");
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const stopAll = useCallback(() => {
    generationRef.current++;
    for (const it of chainRef.current) {
      try { it.src.onended = null; it.src.stop(); } catch { /* already ended */ }
    }
    chainRef.current = [];
    buffersRef.current.clear();
    cancelAnimationFrame(rafRef.current);
  }, []);

  useEffect(() => () => stopAll(), [stopAll]);

  const fetchChunk = useCallback(async (startS: number, gen: number, signal?: AbortSignal): Promise<QueuedChunk | null> => {
    if (!audioId || !ctxRef.current) return null;
    if (IS_STATIC_DEMO) {
      const entry = getBrowserAudio(audioId);
      if (!entry) return null;
      const sr = entry.sampleRate;
      const endS = Math.min(startS + CHUNK_S, duration);
      const i0 = Math.max(0, Math.floor(startS * sr));
      const i1 = Math.min(entry.samples.length, Math.floor(endS * sr));
      const len = Math.max(1, i1 - i0);
      const buf = ctxRef.current.createBuffer(1, len, sr);
      buf.getChannelData(0).set(entry.samples.subarray(i0, i0 + len));
      // playback duration in real wall-clock seconds at `speed`
      return { buf, startS, endS, dur: (len / sr) / Math.max(0.05, speed) };
    }
    const qs: Record<string, string | number> = { start: startS, seconds: CHUNK_S, speed };
    if (bpLow != null) qs.bp_low = bpLow;
    if (bpHigh != null) qs.bp_high = bpHigh;
    const cached = buffersRef.current.get(Math.round(startS * 1000));
    if (cached) return { buf: cached, startS, endS: Math.min(startS + CHUNK_S, duration), dur: cached.duration };
    try {
      const r = await fetch(streamUrl(audioId, qs), { signal });
      if (!r.ok || gen !== generationRef.current) return null;
      const ab = await r.arrayBuffer();
      const buf = await ctxRef.current.decodeAudioData(ab);
      if (gen !== generationRef.current) return null;
      buffersRef.current.set(Math.round(startS * 1000), buf);
      return { buf, startS, endS: Math.min(startS + CHUNK_S, duration), dur: buf.duration };
    } catch {
      return gen === generationRef.current ? null : null;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [audioId, duration, speed, bpLow, bpHigh]);

  const schedule = useCallback(async (fromS: number, gen: number) => {
    if (!ctxRef.current || gen !== generationRef.current) return;
    const ctx = ctxRef.current;
    let cursorT = Math.max(ctx.currentTime + 0.05, ...chainRef.current.map((i) => i.startedAt + i.chunk.dur));
    if (chainRef.current.length === 0) cursorT = ctx.currentTime + 0.08;
    let nextStart = fromS;
    // play several ahead so joins are seamless; prefetch continues in tick()
    for (let k = 0; k < 4 && gen === generationRef.current; k++) {
      if (nextStart >= duration - 0.05) break;
      const chunk = await fetchChunk(nextStart, gen);
      if (!chunk || gen !== generationRef.current) return;
      const node = ctx.createBufferSource();
      node.buffer = chunk.buf;
      if (IS_STATIC_DEMO) {
        node.playbackRate.value = speed;
        if (bpLow != null || bpHigh != null) {
          const lo = Math.max(20, bpLow ?? 20);
          const hi = Math.min(ctx.sampleRate / 2 - 50, bpHigh ?? ctx.sampleRate / 2 - 50);
          const filter = ctx.createBiquadFilter();
          filter.type = "bandpass";
          const fc = Math.sqrt(lo * Math.max(lo + 10, hi));
          filter.frequency.value = fc;
          filter.Q.value = Math.max(0.2, fc / Math.max(10, hi - lo));
          node.connect(filter);
          filter.connect(ctx.destination);
        } else {
          node.connect(ctx.destination);
        }
      } else {
        node.connect(ctx.destination);
      }
      const item = { src: node, chunk, startedAt: cursorT };
      chainRef.current.push(item);
      node.onended = () => {
        chainRef.current = chainRef.current.filter((i) => i !== item);
        buffersRef.current.delete(Math.round(chunk.startS * 1000));
        if (chainRef.current.length === 0 && gen === generationRef.current) {
          onPlayingChange(false);
        }
      };
      node.start(cursorT);
      cursorT += chunk.dur;
      nextStart = chunk.endS;
    }
  }, [duration, fetchChunk, onPlayingChange]);

  const tick = useCallback(() => {
    const ctx = ctxRef.current;
    if (!ctx) return;
    const now = ctx.currentTime;
    const active = chainRef.current.find((i) => now >= i.startedAt && now < i.startedAt + i.chunk.dur);
    if (active) {
      const frac = (now - active.startedAt) / active.chunk.dur;
      // at speed<1 the buffer is time-expanded: absolute advance = frac * span
      const t = active.chunk.startS + frac * (active.chunk.endS - active.chunk.startS);
      playheadRef.current = Math.min(t, duration);
      const ms = performance.now();
      if (ms - lastNotify.current > 120) {
        lastNotify.current = ms;
        onPlayhead?.(playheadRef.current);
        setPosText(`${fmtClock(playheadRef.current, 9999, duration)} / ${fmtClock(duration, 9999, duration)}`);
      }
      // lookahead prefetch: keep at least ~2 chunks queued beyond the active one
      if (chainRef.current.length <= 2) {
        const last = chainRef.current[chainRef.current.length - 1];
        if (last && last.chunk.endS < duration - 0.05) {
          void schedule(last.chunk.endS, generationRef.current);
        }
      }
    }
    rafRef.current = requestAnimationFrame(tick);
  }, [duration, playheadRef, onPlayhead, schedule]);

  const play = useCallback(async (fromS: number) => {
    if (!audioId) return;
    if (!ctxRef.current) ctxRef.current = new AudioContext();
    const ctx = ctxRef.current;
    if (ctx.state === "suspended") await ctx.resume();
    stopAll();
    const gen = ++generationRef.current;
    playheadRef.current = fromS;
    onPlayingChange(true);
    cancelAnimationFrame(rafRef.current);
    rafRef.current = requestAnimationFrame(tick);
    await schedule(fromS, gen);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [audioId, stopAll, schedule, tick, onPlayingChange]);

  const pause = useCallback(() => {
    stopAll();
    onPlayingChange(false);
  }, [stopAll, onPlayingChange]);

  // react to external play/pause + seek signals
  const lastSeekNonce = useRef(-1);
  useEffect(() => {
    if (seekSignal && seekSignal.nonce !== lastSeekNonce.current) {
      lastSeekNonce.current = seekSignal.nonce;
      if (playing) void play(seekSignal.t);
      else playheadRef.current = seekSignal.t;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seekSignal]);

  useEffect(() => {
    if (playing && chainRef.current.length === 0) void play(playheadRef.current);
    if (!playing && chainRef.current.length > 0) pause();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing]);

  // speed / filter change mid-playback: restart chunk chain at playhead
  const cfgKey = `${audioId}|${duration}|${speed}|${bpLow ?? ""}|${bpHigh ?? ""}`;
  const lastCfg = useRef(cfgKey);
  useEffect(() => {
    if (lastCfg.current !== cfgKey) {
      lastCfg.current = cfgKey;
      if (playing) void play(playheadRef.current);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cfgKey]);

  // file switch: hard stop, no ghost streams
  useEffect(() => {
    stopAll();
    playheadRef.current = 0;
    setPosText(`00:00.0 / ${fmtClock(duration, 9999, duration)}`);
    onPlayingChange(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [audioId]);

  // position readout follows external playhead moves (clicks on timeline)
  useEffect(() => {
    const iv = window.setInterval(() => {
      if (!playing) setPosText(`${fmtClock(playheadRef.current, 9999, duration)} / ${fmtClock(duration, 9999, duration)}`);
    }, 250);
    return () => window.clearInterval(iv);
  }, [duration, playing, playheadRef]);

  return (
    <div className="flex items-center gap-4 py-2" data-testid="streaming-player">
      <button
        className="flex h-9 w-9 flex-none items-center justify-center rounded-full border border-hairline text-[12px] hover:border-secondary"
        onClick={() => (playing ? pause() : void play(playheadRef.current))}
        aria-label={playing ? "Pause" : "Play"}
      >
        {playing ? "❚❚" : "▶"}
      </button>
      <canvas ref={canvasRef} style={{ display: "none" }} />
      <span className="note mono hidden sm:inline">
        {audioId ? `streaming · ${fmtBytes(0)}` : "—"}
      </span>
      <span className="mono min-w-[130px] text-right text-[11px] text-secondary" data-testid="player-pos">
        {posText}
      </span>
    </div>
  );
}
