#pragma once

namespace gpuvm {

// Self-contained, zero-CDN HTML5 Remote Desktop Client for macOS Safari/Chrome/Firefox
// Supports:
//   1. Zero-latency RTX NVENC H.264 -> WebCodecs VideoDecoder (<canvas>, ~15ms latency)
//   2. RTX NVENC H.264 -> Fragmented MP4 MSE (<video>, works even on non-localhost HTTP)
//   3. Lossless PNG Fallback over WebSocket
//   4. Full MacBook Keyboard (KeyboardEvent.code -> Linux evdev), Absolute Mouse + Wheel
//   5. Built-in Bidirectional Guest Serial UART Console Drawer
static constexpr const char kWebDesktopHtml[] = R"GPUVM_HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>gpuvm — NVENC Remote Desktop</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #111827;
    --panel2: #1a2333;
    --border: #263248;
    --text: #e5edf8;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
    user-select: none; -webkit-user-select: none;
  }
  #app { display: flex; flex-direction: column; width: 100%; height: 100%; }
  #topbar {
    height: 44px; min-height: 44px; padding: 0 12px;
    background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 10px; font-size: 12px;
    z-index: 10;
  }
  .brand { font-weight: 700; letter-spacing: 0.3px; color: var(--accent); display: flex; align-items: center; gap: 7px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--warn); display: inline-block; }
  .dot.ok { background: var(--ok); box-shadow: 0 0 8px var(--ok); }
  .dot.err { background: var(--err); }
  .sep { width: 1px; height: 20px; background: var(--border); }
  .hud { color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; white-space: nowrap; }
  .hud b { color: var(--text); font-weight: 600; }
  .spacer { flex: 1; }
  button, select {
    background: var(--panel2); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 4px 9px; font-size: 12px; cursor: pointer;
    transition: border-color .15s, background .15s;
  }
  button:hover, select:hover { border-color: var(--accent); background: #223049; }
  button.active { border-color: var(--accent); color: var(--accent); }
  #main {
    flex: 1; display: flex; min-height: 0; position: relative;
    background: radial-gradient(circle at center, #111929 0%, #070a10 100%);
  }
  #stage-wrap {
    flex: 1; display: flex; align-items: center; justify-content: center;
    overflow: hidden; position: relative; outline: none;
  }
  #stage {
    position: relative; display: flex; align-items: center; justify-content: center;
    box-shadow: 0 18px 60px rgba(0,0,0,0.65);
    border: 1px solid #233044; background: #000;
    cursor: crosshair; touch-action: none;
  }
  #stage.focused { border-color: var(--accent); }
  #canvas, #video, #img {
    display: none; width: 100%; height: 100%; object-fit: fill;
  }
  #canvas.active, #video.active, #img.active { display: block; }
  #overlay {
    position: absolute; inset: 0; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 10px;
    background: rgba(7, 10, 16, 0.78); color: var(--text);
    font-size: 14px; pointer-events: none; transition: opacity .2s;
  }
  #overlay.hidden { opacity: 0; }
  #console-drawer {
    width: 420px; max-width: 45vw; background: #0a0e16;
    border-left: 1px solid var(--border);
    display: none; flex-direction: column;
  }
  #console-drawer.open { display: flex; }
  #console-hdr {
    padding: 8px 10px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
    font-size: 12px; color: var(--muted); background: var(--panel);
  }
  #console-out {
    flex: 1; padding: 10px; overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px; line-height: 1.4; color: #c9d8ec;
    white-space: pre-wrap; word-break: break-all;
    user-select: text; -webkit-user-select: text;
  }
  #console-bar {
    display: flex; gap: 6px; padding: 8px;
    border-top: 1px solid var(--border); background: var(--panel);
  }
  #console-in {
    flex: 1; background: #06090f; color: var(--text);
    border: 1px solid var(--border); border-radius: 5px;
    padding: 5px 8px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; outline: none;
  }
  #console-in:focus { border-color: var(--accent); }
  #paste-modal {
    position: fixed; inset: 0; background: rgba(0,0,0,0.6);
    display: none; align-items: center; justify-content: center; z-index: 50;
  }
  #paste-modal.open { display: flex; }
  .modal-card {
    width: 460px; max-width: 92vw; background: var(--panel);
    border: 1px solid var(--border); border-radius: 10px; padding: 16px;
    display: flex; flex-direction: column; gap: 10px;
  }
  .modal-card textarea {
    width: 100%; height: 110px; background: #070b12; color: var(--text);
    border: 1px solid var(--border); border-radius: 6px; padding: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
  }
  .modal-actions { display: flex; justify-content: flex-end; gap: 8px; }
</style>
</head>
<body>
<div id="app">
  <div id="topbar">
    <div class="brand"><span id="dot" class="dot"></span>gpuvm NVENC</div>
    <div class="sep"></div>
    <div class="hud" id="hud-mode">Mode: <b>Connecting…</b></div>
    <div class="hud" id="hud-res"><b>—</b></div>
    <div class="hud" id="hud-fps">FPS: <b>0</b></div>
    <div class="hud" id="hud-kbps">Rate: <b>0</b> kbps</div>
    <div class="hud" id="hud-rtt">RTT: <b>—</b></div>
    <div class="spacer"></div>
    <select id="sel-mode" title="Video transport mode">
      <option value="auto">Auto (NVENC H.264)</option>
      <option value="webcodecs">WebCodecs (Ultra-Low Latency)</option>
      <option value="mse">MSE fMP4 (HTTP Compatible)</option>
      <option value="png">Lossless PNG</option>
    </select>
    <button id="btn-kf" title="Force immediate NVENC IDR keyframe">IDR</button>
    <button id="btn-paste" title="Type text into desktop keyboard">Paste</button>
    <button id="btn-cad" title="Send Ctrl+Alt+Del">Ctrl+Alt+Del</button>
    <button id="btn-shot" title="Download PNG screenshot">PNG</button>
    <button id="btn-console" title="Toggle Guest UART Serial Console">Console</button>
    <button id="btn-fs" title="Fullscreen">Fullscreen</button>
  </div>

  <div id="main">
    <div id="stage-wrap" tabindex="0">
      <div id="stage">
        <canvas id="canvas"></canvas>
        <video id="video" muted autoplay playsinline></video>
        <img id="img" alt="gpuvm framebuffer">
        <div id="overlay"><div id="overlay-msg">Connecting to gpuvm RTX NVENC…</div></div>
      </div>
    </div>

    <div id="console-drawer">
      <div id="console-hdr">
        <span>Guest Serial Console (/dev/ttyS0)</span>
        <div style="display:flex;gap:6px">
          <button id="btn-ctrlc" title="Send Ctrl+C to serial console">^C</button>
          <button id="btn-clear-con">Clear</button>
        </div>
      </div>
      <div id="console-out"></div>
      <div id="console-bar">
        <input id="console-in" type="text" placeholder="Type shell command and press Enter…" autocomplete="off" spellcheck="false">
        <button id="btn-send-con">Send</button>
      </div>
    </div>
  </div>
</div>

<div id="paste-modal">
  <div class="modal-card">
    <div style="font-weight:600;font-size:13px">Type Text Into Guest Desktop (VirtIO Keyboard)</div>
    <textarea id="paste-text" placeholder="Paste or type ASCII text here…"></textarea>
    <div class="modal-actions">
      <button id="btn-paste-cancel">Cancel</button>
      <button id="btn-paste-go" style="border-color:var(--accent);color:var(--accent)">Type Into Desktop</button>
    </div>
  </div>
</div>

<script>
(() => {
  // Complete physical KeyboardEvent.code -> Linux evdev KEY_* scancode map
  const CODE_TO_EVDEV = {
    Escape:1, Digit1:2, Digit2:3, Digit3:4, Digit4:5, Digit5:6, Digit6:7, Digit7:8, Digit8:9, Digit9:10, Digit0:11,
    Minus:12, Equal:13, Backspace:14, Tab:15,
    KeyQ:16, KeyW:17, KeyE:18, KeyR:19, KeyT:20, KeyY:21, KeyU:22, KeyI:23, KeyO:24, KeyP:25,
    BracketLeft:26, BracketRight:27, Enter:28, ControlLeft:29,
    KeyA:30, KeyS:31, KeyD:32, KeyF:33, KeyG:34, KeyH:35, KeyJ:36, KeyK:37, KeyL:38,
    Semicolon:39, Quote:40, Backquote:41, ShiftLeft:42, Backslash:43,
    KeyZ:44, KeyX:45, KeyC:46, KeyV:47, KeyB:48, KeyN:49, KeyM:50,
    Comma:51, Period:52, Slash:53, ShiftRight:54, NumpadMultiply:55, AltLeft:56, Space:57, CapsLock:58,
    F1:59, F2:60, F3:61, F4:62, F5:63, F6:64, F7:65, F8:66, F9:67, F10:68,
    NumLock:69, ScrollLock:70,
    Numpad7:71, Numpad8:72, Numpad9:73, NumpadSubtract:74,
    Numpad4:75, Numpad5:76, Numpad6:77, NumpadAdd:78,
    Numpad1:79, Numpad2:80, Numpad3:81, Numpad0:82, NumpadDecimal:83,
    IntlBackslash:86, F11:87, F12:88,
    NumpadEnter:96, ControlRight:97, NumpadDivide:98, PrintScreen:99, AltRight:100,
    Home:102, ArrowUp:103, PageUp:104, ArrowLeft:105, ArrowRight:106, End:107,
    ArrowDown:108, PageDown:109, Insert:110, Delete:111,
    MetaLeft:125, MetaRight:126, ContextMenu:127
  };

  // ASCII -> [evdevCode, needShift] for Paste-as-Keystrokes
  const ASCII_MAP = {
    '\n':[28,0], '\t':[15,0], ' ':[57,0],
    '1':[2,0],'!':[2,1],'2':[3,0],'@':[3,1],'3':[4,0],'#':[4,1],'4':[5,0],'$':[5,1],'5':[6,0],'%':[6,1],
    '6':[7,0],'^':[7,1],'7':[8,0],'&':[8,1],'8':[9,0],'*':[9,1],'9':[10,0],'(':[10,1],'0':[11,0],')':[11,1],
    '-':[12,0],'_':[12,1],'=':[13,0],'+':[13,1],'[':[26,0],'{':[26,1],']':[27,0],'}':[27,1],
    '\\':[43,0],'|':[43,1],';':[39,0],':':[39,1],"'":[40,0],'"':[40,1],'`':[41,0],'~':[41,1],
    ',':[51,0],'<':[51,1],'.':[52,0],'>':[52,1],'/':[53,0],'?':[53,1],
    a:[30,0],b:[48,0],c:[46,0],d:[32,0],e:[18,0],f:[33,0],g:[34,0],h:[35,0],i:[23,0],j:[36,0],
    k:[37,0],l:[38,0],m:[50,0],n:[49,0],o:[24,0],p:[25,0],q:[16,0],r:[19,0],s:[31,0],t:[20,0],
    u:[22,0],v:[47,0],w:[17,0],x:[45,0],y:[21,0],z:[44,0]
  };

  const $ = id => document.getElementById(id);
  const dot = $('dot'), hudMode = $('hud-mode'), hudRes = $('hud-res'),
        hudFps = $('hud-fps'), hudKbps = $('hud-kbps'), hudRtt = $('hud-rtt'),
        selMode = $('sel-mode'), stageWrap = $('stage-wrap'), stage = $('stage'),
        canvas = $('canvas'), video = $('video'), img = $('img'),
        overlay = $('overlay'), overlayMsg = $('overlay-msg'),
        conDrawer = $('console-drawer'), conOut = $('console-out'), conIn = $('console-in');
  const ctx = canvas.getContext('2d', { alpha: false });

  let ws = null;
  let fbW = 1024, fbH = 600;
  let activeMode = 'auto';
  let desiredMode = 'auto';
  let serverNvenc = false;
  let serverEncoder = 'H.264';
  let desktopFocused = false;
  const pressedKeys = new Set();

  // Stats counters
  let framesInWin = 0, bytesInWin = 0;
  setInterval(() => {
    hudFps.innerHTML = 'FPS: <b>' + framesInWin + '</b>';
    hudKbps.innerHTML = 'Rate: <b>' + Math.round((bytesInWin * 8) / 1000) + '</b> kbps';
    framesInWin = 0; bytesInWin = 0;
    if (ws && ws.readyState === 1) {
      ws.send(JSON.stringify({ type: 'ping', t: performance.now() }));
    }
  }, 1000);

  function layoutStage() {
    const rw = stageWrap.clientWidth - 16;
    const rh = stageWrap.clientHeight - 16;
    if (rw <= 0 || rh <= 0 || fbW <= 0 || fbH <= 0) return;
    const scale = Math.min(rw / fbW, rh / fbH);
    stage.style.width = Math.max(160, Math.floor(fbW * scale)) + 'px';
    stage.style.height = Math.max(90, Math.floor(fbH * scale)) + 'px';
  }
  window.addEventListener('resize', layoutStage);
  layoutStage();

  function setVisibleSurface(kind) {
    canvas.classList.toggle('active', kind === 'canvas');
    video.classList.toggle('active', kind === 'video');
    img.classList.toggle('active', kind === 'img');
  }

  function showOverlay(msg) {
    if (msg) { overlayMsg.textContent = msg; overlay.classList.remove('hidden'); }
    else overlay.classList.add('hidden');
  }

  // ==================== WebCodecs Decoder (Safari 16.4+ & Chrome) ====================
  let decoder = null;
  let wcConfigured = false;
  let wcGotKey = false;

  function resetWebCodecs() {
    wcConfigured = false; wcGotKey = false;
    if (decoder) { try { decoder.close(); } catch (_) {} decoder = null; }
  }

  async function configureWebCodecs(w, h, codecStr, avccBytes) {
    resetWebCodecs();
    fbW = w; fbH = h;
    canvas.width = w; canvas.height = h;
    hudRes.innerHTML = '<b>' + w + '×' + h + '</b>';
    layoutStage();

    const baseCfg = {
      codec: codecStr,
      codedWidth: w,
      codedHeight: h,
      description: avccBytes,
      optimizeForLatency: true
    };
    let cfg = { ...baseCfg, hardwareAcceleration: 'prefer-hardware' };
    try {
      const sup = await VideoDecoder.isConfigSupported(cfg);
      if (!sup.supported) {
        cfg = { ...baseCfg, hardwareAcceleration: 'no-preference' };
        const sup2 = await VideoDecoder.isConfigSupported(cfg);
        if (!sup2.supported) throw new Error('Codec unsupported: ' + codecStr);
      }
      decoder = new VideoDecoder({
        output: frame => {
          ctx.drawImage(frame, 0, 0, canvas.width, canvas.height);
          frame.close();
          framesInWin++;
          showOverlay(null);
        },
        error: e => {
          console.error('[WebCodecs] decode error:', e);
          if (desiredMode === 'auto') switchMode('mse');
          else requestKeyframe();
        }
      });
      decoder.configure(cfg);
      wcConfigured = true;
      wcGotKey = false;
      setVisibleSurface('canvas');
      hudMode.innerHTML = 'Mode: <b>WebCodecs · ' + serverEncoder + ' (' + codecStr + ')</b>';
    } catch (err) {
      console.warn('[WebCodecs] fallback to MSE:', err);
      switchMode('mse');
    }
  }

  function feedWebCodecs(isKey, ptsUs, data) {
    if (!wcConfigured || !decoder || decoder.state !== 'configured') return;
    if (!wcGotKey) {
      if (!isKey) { requestKeyframe(); return; }
      wcGotKey = true;
    }
    if (decoder.decodeQueueSize > 3 && !isKey) {
      // Drop stale P-frames to keep latency ultra-low
      wcGotKey = false;
      requestKeyframe();
      return;
    }
    try {
      decoder.decode(new EncodedVideoChunk({
        type: isKey ? 'key' : 'delta',
        timestamp: ptsUs,
        data
      }));
    } catch (e) {
      console.warn('[WebCodecs] chunk error:', e);
      wcGotKey = false;
      requestKeyframe();
    }
  }

  // ==================== MSE Fragmented MP4 Decoder (Universal HTTP) ====================
  let mediaSource = null;
  let sourceBuffer = null;
  let mseQueue = [];
  let mseReady = false;
  let mseUrl = null;

  function resetMSE() {
    mseQueue = []; mseReady = false;
    sourceBuffer = null;
    if (mediaSource) { try { if (mediaSource.readyState === 'open') mediaSource.endOfStream(); } catch (_) {} mediaSource = null; }
    if (mseUrl) { URL.revokeObjectURL(mseUrl); mseUrl = null; }
    video.removeAttribute('src'); video.load();
  }

  function pumpMSE() {
    if (!sourceBuffer || sourceBuffer.updating || mseQueue.length === 0) return;
    const chunk = mseQueue.shift();
    try {
      sourceBuffer.appendBuffer(chunk);
    } catch (e) {
      console.warn('[MSE] appendBuffer error, resetting:', e);
      switchMode('png');
    }
  }

  function initMSE(codecStr, initSeg) {
    resetMSE();
    const MS = window.MediaSource || window.ManagedMediaSource;
    const mime = 'video/mp4; codecs="' + codecStr + '"';
    if (!MS || !MS.isTypeSupported(mime)) {
      console.warn('[MSE] unsupported mime:', mime);
      switchMode('png');
      return;
    }
    mediaSource = new MS();
    mseUrl = URL.createObjectURL(mediaSource);
    video.src = mseUrl;
    setVisibleSurface('video');
    hudMode.innerHTML = 'Mode: <b>MSE fMP4 · ' + serverEncoder + ' (' + codecStr + ')</b>';

    mediaSource.addEventListener('sourceopen', () => {
      try {
        sourceBuffer = mediaSource.addSourceBuffer(mime);
        sourceBuffer.mode = 'segments';
        sourceBuffer.addEventListener('updateend', () => {
          // Keep live edge tight (<0.3s) and trim old buffer
          if (video.buffered.length > 0) {
            const end = video.buffered.end(video.buffered.length - 1);
            const start = video.buffered.start(0);
            if (end - video.currentTime > 0.35) video.currentTime = Math.max(0, end - 0.04);
            if (end - start > 10 && !sourceBuffer.updating) {
              try { sourceBuffer.remove(start, end - 4); } catch (_) {}
            }
          }
          pumpMSE();
        });
        mseReady = true;
        mseQueue.push(initSeg);
        pumpMSE();
        video.play().catch(() => {});
      } catch (e) {
        console.warn('[MSE] sourceopen failed:', e);
        switchMode('png');
      }
    }, { once: true });
  }

  function feedMSE(seg) {
    if (!mseReady) return;
    if (mseQueue.length > 12) mseQueue.splice(0, mseQueue.length - 2);
    mseQueue.push(seg);
    pumpMSE();
    framesInWin++;
    showOverlay(null);
  }

  // ==================== PNG Fallback ====================
  let lastPngUrl = null;
  function feedPNG(bytes) {
    const blob = new Blob([bytes], { type: 'image/png' });
    const url = URL.createObjectURL(blob);
    setVisibleSurface('img');
    img.onload = () => {
      if (lastPngUrl) URL.revokeObjectURL(lastPngUrl);
      lastPngUrl = url;
      showOverlay(null);
    };
    img.src = url;
    framesInWin++;
    hudMode.innerHTML = 'Mode: <b>Lossless PNG</b>';
  }

  // ==================== Mode Selection & WebSocket ====================
  function pickAutoMode(nvencAvail) {
    if (nvencAvail && typeof window.VideoDecoder === 'function' && window.isSecureContext) {
      return 'webcodecs';
    }
    const MS = window.MediaSource || window.ManagedMediaSource;
    if (nvencAvail && MS) return 'mse';
    return 'png';
  }

  function switchMode(mode) {
    activeMode = mode;
    resetWebCodecs();
    resetMSE();
    if (ws && ws.readyState === 1) {
      ws.send(JSON.stringify({ type: 'mode', mode }));
    }
  }

  function requestKeyframe() {
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'keyframe' }));
  }

  function buildRelUrl(leaf, isWs) {
    let base = window.location.pathname;
    if (base.endsWith('/desktop/') || base.endsWith('/terminal/')) base = base.slice(0, -1);
    const u = new URL('./' + leaf, window.location.origin + base);
    u.search = window.location.search;
    if (isWs) u.protocol = (u.protocol === 'https:') ? 'wss:' : 'ws:';
    return u.toString();
  }

  function connect() {
    ws = new WebSocket(buildRelUrl('ws', true));
    ws.binaryType = 'arraybuffer';

    ws.onopen = () => {
      dot.className = 'dot ok';
      showOverlay('Waiting for first NVENC keyframe…');
    };
    ws.onclose = () => {
      dot.className = 'dot err';
      releaseAllKeys();
      resetWebCodecs();
      resetMSE();
      showOverlay('Disconnected — reconnecting in 1.5s…');
      setTimeout(connect, 1500);
    };
    ws.onerror = () => {};

    ws.onmessage = ev => {
      if (typeof ev.data === 'string') {
        try {
          const m = JSON.parse(ev.data);
          if (m.type === 'hello') {
            fbW = m.w || 1024; fbH = m.h || 600;
            serverNvenc = !!m.nvenc;
            serverEncoder = m.hw_nvenc ? 'NVENC' : (m.encoder ? 'H.264' : 'PNG');
            hudRes.innerHTML = '<b>' + fbW + '×' + fbH + '</b>';
            layoutStage();
            const chosen = (desiredMode === 'auto') ? pickAutoMode(serverNvenc) : desiredMode;
            switchMode(chosen);
          } else if (m.type === 'pong') {
            const rtt = Math.max(0, Math.round(performance.now() - m.t));
            hudRtt.innerHTML = 'RTT: <b>' + rtt + ' ms</b>';
          } else if (m.type === 'uart' && typeof m.data === 'string') {
            appendConsole(m.data);
          }
        } catch (_) {}
        return;
      }

      const buf = new Uint8Array(ev.data);
      if (buf.length < 2) return;
      bytesInWin += buf.length;
      const view = new DataView(ev.data);
      const t = buf[0];

      if (t === 0x01) { // WebCodecs avcC Config
        const w = view.getUint16(1, false);
        const h = view.getUint16(3, false);
        const clen = buf[5];
        const codecStr = new TextDecoder().decode(buf.subarray(6, 6 + clen));
        const avcc = buf.slice(6 + clen);
        configureWebCodecs(w, h, codecStr, avcc);
      } else if (t === 0x02) { // WebCodecs AVCC Access Unit
        const isKey = (buf[1] & 1) !== 0;
        const hi = view.getUint32(2, false), lo = view.getUint32(6, false);
        const ptsUs = hi * 4294967296 + lo;
        feedWebCodecs(isKey, ptsUs, buf.subarray(10));
      } else if (t === 0x03) { // MSE fMP4 Init Segment
        const clen = buf[1];
        const codecStr = new TextDecoder().decode(buf.subarray(2, 2 + clen));
        const initSeg = buf.slice(2 + clen);
        initMSE(codecStr, initSeg);
      } else if (t === 0x04) { // MSE fMP4 Media Segment
        feedMSE(buf.slice(2));
      } else if (t === 0x05) { // PNG Frame
        feedPNG(buf.subarray(1));
      }
    };
  }

  // ==================== Reliable Mouse + Wheel Input ====================
  let lastMouseBtn = 0;
  let lastMoveTs = 0;
  let wheelAccY = 0, wheelAccX = 0;

  function sendMouse(e, force) {
    if (!ws || ws.readyState !== 1) return;
    const now = performance.now();
    const mask = (e.buttons & 1) | ((e.buttons & 4) ? 2 : 0) | ((e.buttons & 2) ? 4 : 0);
    if (!force && mask === lastMouseBtn && (now - lastMoveTs) < 12) return;
    lastMoveTs = now;
    lastMouseBtn = mask;

    const r = stage.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const nx = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    const ny = Math.min(1, Math.max(0, (e.clientY - r.top) / r.height));
    const ax = Math.round(nx * 32767);
    const ay = Math.round(ny * 32767);

    const pkt = new Uint8Array(6);
    pkt[0] = 0x10;
    pkt[1] = mask;
    pkt[2] = (ax >> 8) & 0xFF; pkt[3] = ax & 0xFF;
    pkt[4] = (ay >> 8) & 0xFF; pkt[5] = ay & 0xFF;
    ws.send(pkt);
  }

  stage.addEventListener('pointerdown', e => {
    e.preventDefault();
    desktopFocused = true;
    stage.classList.add('focused');
    stageWrap.focus({ preventScroll: true });
    try { stage.setPointerCapture(e.pointerId); } catch (_) {}
    sendMouse(e, true);
  });
  stage.addEventListener('pointermove', e => sendMouse(e, false));
  stage.addEventListener('pointerup', e => {
    e.preventDefault();
    try { stage.releasePointerCapture(e.pointerId); } catch (_) {}
    sendMouse(e, true);
  });
  stage.addEventListener('pointercancel', e => sendMouse(e, true));
  stage.addEventListener('contextmenu', e => e.preventDefault());

  stage.addEventListener('wheel', e => {
    e.preventDefault();
    if (!ws || ws.readyState !== 1) return;
    const step = (e.deltaMode === 1) ? 1 : 40;
    wheelAccY += e.deltaY / step;
    wheelAccX += e.deltaX / step;
    const dy = -Math.trunc(wheelAccY); // Linux REL_WHEEL: +1 = scroll up
    const dx =  Math.trunc(wheelAccX);
    if (dy !== 0 || dx !== 0) {
      wheelAccY += dy;
      wheelAccX -= dx;
      const pkt = new Int8Array(3);
      pkt[0] = 0x11;
      pkt[1] = Math.max(-127, Math.min(127, dy));
      pkt[2] = Math.max(-127, Math.min(127, dx));
      ws.send(pkt);
    }
  }, { passive: false });

  // ==================== Reliable MacBook Keyboard Input ====================
  function sendKey(evdevCode, down) {
    if (!ws || ws.readyState !== 1 || !evdevCode) return;
    const pkt = new Uint8Array(4);
    pkt[0] = 0x12;
    pkt[1] = down ? 1 : 0;
    pkt[2] = (evdevCode >> 8) & 0xFF;
    pkt[3] = evdevCode & 0xFF;
    ws.send(pkt);
  }

  function releaseAllKeys() {
    for (const code of pressedKeys) sendKey(code, 0);
    pressedKeys.clear();
  }

  function isTextInputFocused() {
    const a = document.activeElement;
    return a && (a.tagName === 'INPUT' || a.tagName === 'TEXTAREA' || a.tagName === 'SELECT');
  }

  window.addEventListener('keydown', e => {
    if (isTextInputFocused()) return;
    const kc = CODE_TO_EVDEV[e.code];
    if (!kc) return;
    // Allow browser DevTools (Cmd+Opt+I) or Reload (Cmd+R) if desktop isn't focused
    if (!desktopFocused && (e.metaKey || e.ctrlKey)) return;
    e.preventDefault();
    e.stopPropagation();
    pressedKeys.add(kc);
    sendKey(kc, 1);
  }, true);

  window.addEventListener('keyup', e => {
    if (isTextInputFocused()) return;
    const kc = CODE_TO_EVDEV[e.code];
    if (!kc) return;
    if (pressedKeys.has(kc) || desktopFocused) {
      e.preventDefault();
      e.stopPropagation();
      pressedKeys.delete(kc);
      sendKey(kc, 0);
    }
  }, true);

  window.addEventListener('blur', () => {
    desktopFocused = false;
    stage.classList.remove('focused');
    releaseAllKeys();
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) releaseAllKeys(); });

  // ==================== Toolbar & Serial Console ====================
  selMode.addEventListener('change', () => {
    desiredMode = selMode.value;
    const chosen = (desiredMode === 'auto') ? pickAutoMode(serverNvenc) : desiredMode;
    switchMode(chosen);
  });
  $('btn-kf').onclick = () => requestKeyframe();
  $('btn-cad').onclick = () => {
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'cad' }));
  };
  $('btn-shot').onclick = () => {
    const a = document.createElement('a');
    const u = new URL(buildRelUrl('frame.png', false));
    u.searchParams.set('t', String(Date.now()));
    a.href = u.toString();
    a.download = 'gpuvm-screenshot.png';
    a.click();
  };
  $('btn-fs').onclick = () => {
    if (!document.fullscreenElement) stageWrap.requestFullscreen().catch(() => {});
    else document.exitFullscreen().catch(() => {});
  };

  // Paste-as-Keystrokes modal
  $('btn-paste').onclick = () => {
    $('paste-modal').classList.add('open');
    $('paste-text').value = '';
    $('paste-text').focus();
  };
  $('btn-paste-cancel').onclick = () => $('paste-modal').classList.remove('open');
  $('btn-paste-go').onclick = async () => {
    const txt = $('paste-text').value;
    $('paste-modal').classList.remove('open');
    for (const ch of txt) {
      const lower = ch.toLowerCase();
      let entry = ASCII_MAP[ch];
      let shift = 0;
      if (!entry && ASCII_MAP[lower]) { entry = ASCII_MAP[lower]; shift = (ch !== lower) ? 1 : 0; }
      else if (entry) { shift = entry[1]; }
      if (!entry) continue;
      if (shift) sendKey(42, 1);
      sendKey(entry[0], 1);
      await new Promise(r => setTimeout(r, 10));
      sendKey(entry[0], 0);
      if (shift) sendKey(42, 0);
      await new Promise(r => setTimeout(r, 10));
    }
  };

  // Serial console drawer
  function appendConsole(str) {
    conOut.textContent += str;
    if (conOut.textContent.length > 65536) {
      conOut.textContent = conOut.textContent.slice(-49152);
    }
    conOut.scrollTop = conOut.scrollHeight;
  }
  $('btn-console').onclick = () => {
    const open = conDrawer.classList.toggle('open');
    $('btn-console').classList.toggle('active', open);
    setTimeout(layoutStage, 20);
  };
  $('btn-clear-con').onclick = () => { conOut.textContent = ''; };
  $('btn-ctrlc').onclick = () => {
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'uart_in', data: '\x03' }));
  };
  function sendConsoleLine() {
    if (!ws || ws.readyState !== 1) return;
    ws.send(JSON.stringify({ type: 'uart_in', data: conIn.value + '\n' }));
    conIn.value = '';
  }
  $('btn-send-con').onclick = sendConsoleLine;
  conIn.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); sendConsoleLine(); } });

  connect();
})();
</script>
</body>
</html>
)GPUVM_HTML";

// Self-contained, zero-CDN Dark-Mode Browser Web-Terminal for headless server & desktop VMs
static constexpr const char kWebTerminalHtml[] = R"GPUVM_TERM_HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>gpuvm — Web Terminal</title>
<style>
  :root {
    --bg: #080c12;
    --panel: #101722;
    --panel2: #182232;
    --border: #243146;
    --text: #dce7f7;
    --muted: #8395b0;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
  }
  #app { display: flex; flex-direction: column; width: 100%; height: 100%; }
  #topbar {
    height: 44px; min-height: 44px; padding: 0 12px;
    background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 10px; font-size: 12px;
  }
  .brand { font-weight: 700; color: var(--accent); display: flex; align-items: center; gap: 7px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--warn); display: inline-block; }
  .dot.ok { background: var(--ok); box-shadow: 0 0 8px var(--ok); }
  .dot.err { background: var(--err); }
  .hud { color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }
  .spacer { flex: 1; }
  button {
    background: var(--panel2); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 4px 10px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); background: #223049; }
  #term-wrap {
    flex: 1; min-height: 0; padding: 12px 14px; overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 13px; line-height: 1.45; color: var(--text);
    white-space: pre-wrap; word-break: break-word; outline: none;
    background: #06090f; cursor: text;
  }
  #term-wrap:focus { box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.35); }
  #cmdbar {
    display: flex; gap: 8px; padding: 8px 12px;
    background: var(--panel); border-top: 1px solid var(--border);
  }
  #cmdin {
    flex: 1; background: #06090f; color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 6px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.5px; outline: none;
  }
  #cmdin:focus { border-color: var(--accent); }
</style>
</head>
<body>
<div id="app">
  <div id="topbar">
    <div class="brand"><span id="dot" class="dot"></span>gpuvm Terminal</div>
    <div class="hud" id="status">Connecting…</div>
    <div class="spacer"></div>
    <button id="btn-ctrlc" title="Send Ctrl+C">^C</button>
    <button id="btn-ctrld" title="Send Ctrl+D">^D</button>
    <button id="btn-enter" title="Send Enter">Enter</button>
    <button id="btn-clear" title="Clear terminal screen">Clear</button>
  </div>
  <div id="term-wrap" tabindex="0"></div>
  <div id="cmdbar">
    <input id="cmdin" type="text" placeholder="Type command and press Enter (or click terminal above for raw interactive keys)…" autocomplete="off" spellcheck="false">
    <button id="btn-send">Send</button>
  </div>
</div>
<script>
(() => {
  const $ = id => document.getElementById(id);
  const dot = $('dot'), statusEl = $('status'), term = $('term-wrap'), cmdin = $('cmdin');
  let ws = null;
  let textBuf = '';

  function buildRelUrl(leaf, isWs) {
    let base = window.location.pathname;
    if (base.endsWith('/desktop/') || base.endsWith('/terminal/')) base = base.slice(0, -1);
    const u = new URL('./' + leaf, window.location.origin + base);
    u.search = window.location.search;
    if (isWs) u.protocol = (u.protocol === 'https:') ? 'wss:' : 'ws:';
    return u.toString();
  }

  function stripAnsi(s) {
    return s.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, '').replace(/\x1b\][^\x07]*\x07/g, '');
  }

  function appendOutput(chunk) {
    const clean = stripAnsi(chunk).replace(/\r\n/g, '\n');
    for (let i = 0; i < clean.length; i++) {
      const ch = clean[i];
      if (ch === '\b' || ch === '\x7f') {
        if (textBuf.length > 0 && textBuf[textBuf.length - 1] !== '\n') textBuf = textBuf.slice(0, -1);
      } else if (ch === '\r') {
        const nl = textBuf.lastIndexOf('\n');
        textBuf = (nl >= 0) ? textBuf.slice(0, nl + 1) : '';
      } else {
        textBuf += ch;
      }
    }
    if (textBuf.length > 131072) textBuf = textBuf.slice(-98304);
    term.textContent = textBuf;
    term.scrollTop = term.scrollHeight;
  }

  function sendUart(data) {
    if (ws && ws.readyState === 1 && data.length > 0) {
      ws.send(JSON.stringify({ type: 'uart_in', data }));
    }
  }

  function connect() {
    ws = new WebSocket(buildRelUrl('ws', true));
    ws.onopen = () => {
      dot.className = 'dot ok';
      statusEl.textContent = 'Connected (/dev/ttyS0)';
      ws.send(JSON.stringify({ type: 'mode', mode: 'terminal' }));
    };
    ws.onclose = () => {
      dot.className = 'dot err';
      statusEl.textContent = 'Disconnected — reconnecting…';
      setTimeout(connect, 1500);
    };
    ws.onerror = () => {};
    ws.onmessage = ev => {
      if (typeof ev.data !== 'string') return;
      try {
        const m = JSON.parse(ev.data);
        if (m.type === 'hello') {
          ws.send(JSON.stringify({ type: 'mode', mode: 'terminal' }));
        } else if (m.type === 'uart' && typeof m.data === 'string') {
          appendOutput(m.data);
        }
      } catch (_) {}
    };
  }

  term.addEventListener('keydown', e => {
    if (e.metaKey && (e.key === 'c' || e.key === 'v' || e.key === 'r')) return;
    if (e.ctrlKey && !e.altKey && !e.metaKey && e.key.length === 1) {
      const code = e.key.toUpperCase().charCodeAt(0) - 64;
      if (code >= 1 && code <= 26) {
        e.preventDefault();
        sendUart(String.fromCharCode(code));
        return;
      }
    }
    const map = {
      Enter: '\r', Backspace: '\x7f', Tab: '\t', Escape: '\x1b',
      ArrowUp: '\x1b[A', ArrowDown: '\x1b[B', ArrowRight: '\x1b[C', ArrowLeft: '\x1b[D',
      Home: '\x1b[H', End: '\x1b[F', Delete: '\x1b[3~'
    };
    if (map[e.key]) {
      e.preventDefault();
      sendUart(map[e.key]);
    } else if (e.key.length === 1 && !e.ctrlKey && !e.altKey && !e.metaKey) {
      e.preventDefault();
      sendUart(e.key);
    }
  });

  term.addEventListener('paste', e => {
    const txt = (e.clipboardData || window.clipboardData).getData('text');
    if (txt) { e.preventDefault(); sendUart(txt); }
  });

  $('btn-ctrlc').onclick = () => sendUart('\x03');
  $('btn-ctrld').onclick = () => sendUart('\x04');
  $('btn-enter').onclick = () => sendUart('\r');
  $('btn-clear').onclick = () => { textBuf = ''; term.textContent = ''; };
  function sendLine() {
    sendUart(cmdin.value + '\n');
    cmdin.value = '';
  }
  $('btn-send').onclick = sendLine;
  cmdin.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); sendLine(); } });

  connect();
})();
</script>
</body>
</html>
)GPUVM_TERM_HTML";

} // namespace gpuvm
