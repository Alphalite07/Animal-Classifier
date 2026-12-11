"""Minimalist waveform player (Web Audio) with time-expansion.

Self-contained HTML5 component injected via st.components.v1.html.
Audio is passed as a base64 WAV data-URI; the waveform is drawn on a crisp
Canvas from the decoded buffer. Playback-rate pills (0.25× · 0.5× · 1.0×)
time-expand ultrasonic content into audible range — the marine
bioacoustician's everyday need. Speed, playhead and timer are pure client
state; the server only ships bytes.

Design: matches the #09090B canvas exactly, 1px #1E1E22 hairlines, tabular
monospace timer, no chrome. ~96px tall.
"""
from __future__ import annotations
import base64
import io
import numpy as np
import soundfile as sf

_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { background:#09090B; font-family:'IBM Plex Mono', ui-monospace, monospace;
         font-variant-numeric:tabular-nums; overflow:hidden; }
  #wrap { display:flex; align-items:center; gap:14px; padding:10px 4px 6px 4px; }
  #play { width:34px; height:34px; border-radius:50%; border:1px solid #2A2A30;
          background:transparent; color:#F4F4F5; font-size:12px; cursor:pointer; flex:none;
          display:flex; align-items:center; justify-content:center; }
  #play:hover { border-color:#71717A; }
  #wave { flex:1; height:52px; cursor:pointer; display:block; }
  #timer { color:#71717A; font-size:11px; white-space:nowrap; min-width:118px; text-align:right; }
  #speeds { display:flex; gap:6px; flex:none; }
  .sp { border:1px solid #1E1E22; border-radius:999px; background:transparent; color:#71717A;
        font-family:inherit; font-size:11px; padding:3px 10px; cursor:pointer; }
  .sp.on { color:#09090B; background:#F4F4F5; border-color:#F4F4F5; }
  #sr { color:#52525B; font-size:10px; letter-spacing:0.08em; }
</style></head><body>
<div id="wrap">
  <button id="play" title="Play / pause">&#9654;</button>
  <canvas id="wave"></canvas>
  <div id="timer">00:00.0 / 00:00.0</div>
  <div id="speeds">
    <button class="sp" data-r="0.25">0.25&times;</button>
    <button class="sp" data-r="0.5">0.5&times;</button>
    <button class="sp on" data-r="1">1.0&times;</button>
  </div>
</div>
<script>
(function(){
  var DATA = "__DATA_URI__";
  var ctx = new (window.AudioContext || window.webkitAudioContext)();
  var buf = null, src = null, startedAt = 0, offset = 0, playing = false, rate = 1;
  var playBtn = document.getElementById('play');
  var timer = document.getElementById('timer');
  var canvas = document.getElementById('wave');
  var speeds = document.querySelectorAll('.sp');

  function fmt(s){ s = Math.max(0, s); var m = Math.floor(s/60), sec = s - m*60;
    return (m<10?'0':'')+m+':'+(sec<10?'0':'')+sec.toFixed(1); }
  function draw(pos){
    var dpr = window.devicePixelRatio || 1;
    var w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== w*dpr){ canvas.width = w*dpr; canvas.height = h*dpr; }
    var g = canvas.getContext('2d'); g.setTransform(dpr,0,0,dpr,0,0);
    g.clearRect(0,0,w,h);
    if (!buf) return;
    var data = buf.getChannelData(0);
    var step = Math.max(1, Math.floor(data.length / w));
    g.strokeStyle = '#3F3F46'; g.lineWidth = 1; g.beginPath();
    for (var x=0; x<w; x++){
      var i0 = Math.floor(x*step), mn = 1, mx = -1;
      for (var j=0; j<step; j+=Math.max(1, Math.floor(step/8))){
        var v = data[i0+j] || 0; if (v<mn) mn=v; if (v>mx) mx=v;
      }
      var mid = h/2, amp = h*0.46;
      g.moveTo(x+0.5, mid - mx*amp); g.lineTo(x+0.5, mid - mn*amp + 0.5);
    }
    g.stroke();
    var dur = buf.duration;
    if (dur > 0){
      var px = (pos/dur)*w;
      g.strokeStyle = '#F4F4F5'; g.lineWidth = 1;
      g.beginPath(); g.moveTo(px, 2); g.lineTo(px, h-2); g.stroke();
      g.fillStyle = '#F4F4F5';
      g.beginPath(); g.arc(px, 3, 2.5, 0, 7); g.fill();
    }
    timer.textContent = fmt(pos) + ' / ' + fmt(dur);
  }
  function position(){
    if (!playing || !buf) return offset;
    return offset + (ctx.currentTime - startedAt) * rate;
  }
  function stopSrc(){ if (src){ try{ src.onended = null; src.stop(); }catch(e){} src = null; } }
  function play(){
    if (!buf) return;
    stopSrc();
    src = ctx.createBufferSource(); src.buffer = buf; src.playbackRate.value = rate;
    src.connect(ctx.destination);
    var remain = buf.duration - offset;
    if (remain <= 0){ offset = 0; remain = buf.duration; }
    src.onended = function(){ if (playing){ playing = false; offset = 0;
      playBtn.innerHTML = '&#9654;'; draw(0); } };
    src.start(0, offset, remain);
    startedAt = ctx.currentTime; playing = true;
    playBtn.innerHTML = '&#10073;&#10073;';
  }
  function pause(){ offset = position(); playing = false; stopSrc();
    playBtn.innerHTML = '&#9654;'; draw(offset); }
  playBtn.onclick = function(){ if (playing) pause(); else play(); };
  canvas.onclick = function(ev){
    if (!buf) return;
    var r = canvas.getBoundingClientRect();
    offset = ((ev.clientX - r.left) / r.width) * buf.duration;
    if (playing) play(); else draw(offset);
  };
  speeds.forEach(function(b){
    b.onclick = function(){
      speeds.forEach(function(x){ x.classList.remove('on'); });
      b.classList.add('on');
      if (playing){ offset = position(); }
      rate = parseFloat(b.dataset.r);
      if (playing) play(); else draw(offset);
    };
  });
  fetch(DATA).then(function(r){ return r.arrayBuffer(); })
    .then(function(ab){ return ctx.decodeAudioData(ab); })
    .then(function(b){ buf = b; draw(0); })
    .catch(function(e){ timer.textContent = 'decode error'; });
  (function loop(){ if (playing) draw(position()); requestAnimationFrame(loop); })();
  window.addEventListener('resize', function(){ draw(position()); });
})();
</script></body></html>"""


def audio_player_html(waveform: np.ndarray, sr: int) -> str:
    """Full HTML document for the player. waveform plays at its own rate so
    0.25× time-expansion is exact, not a pitch-shift hack."""
    buf = io.BytesIO()
    sf.write(buf, np.asarray(waveform, dtype=np.float32), int(sr), format="WAV")
    data_uri = "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return _TEMPLATE.replace("__DATA_URI__", data_uri)


def render_audio_player(waveform: np.ndarray, sr: int, height: int = 96) -> None:
    """Render inside Streamlit. This is the ONLY legal place the component
    is invoked — keeps the import graph (and tests) simple."""
    if waveform is None or len(waveform) == 0:
        return
    import streamlit as st
    st.components.v1.html(audio_player_html(waveform, sr), height=height, scrolling=False)
