(() => {
  'use strict';

  const video = document.getElementById('video');
  const overlay = document.getElementById('overlay');
  const ctx = overlay.getContext('2d');
  const offscreen = document.createElement('canvas');
  const offctx = offscreen.getContext('2d', { willReadFrequently: false });

  const ui = {
    person: document.getElementById('person'),
    total: document.getElementById('person-total'),
    classes: document.getElementById('classes'),
    line: document.getElementById('line-counts'),
    zone: document.getElementById('zone-counts'),
    qualityHud: document.getElementById('quality-hud'),
    dot: document.getElementById('dot'),
    status: document.getElementById('status'),
    fps: document.getElementById('fps'),
    latency: document.getElementById('latency'),
    camera: document.getElementById('camera'),
    start: document.getElementById('start'),
    stop: document.getElementById('stop'),
    reset: document.getElementById('reset'),
    confDown: document.getElementById('conf-down'),
    confUp: document.getElementById('conf-up'),
    login: document.getElementById('login'),
    password: document.getElementById('password'),
    loginBtn: document.getElementById('login-btn'),
    menuBtn: document.getElementById('menu-btn'),
    menu: document.getElementById('menu'),
    menuClose: document.getElementById('menu-close'),
    hintBar: document.getElementById('hint-bar'),
    modeLabel: document.getElementById('mode-label'),
    stateLabel: document.getElementById('state-label'),
    detectValues: document.getElementById('detect-values'),
    flipCameraBtn: document.getElementById('flip-camera-btn'),
  };

  const TARGET_FPS = 12;
  const SEND_WIDTH = 640;
  let token = null;

  window.__retrolens = { responses: 0, sent: 0, person: 0, painted: false, setLineSends: 0, setZoneSends: 0, confirmedLineNorm: null, confirmedZoneNorm: null, cameraFacing: 'environment', zoom: 1, lockedTrackId: null };

  let ws = null;
  let running = false;
  let inFlight = false;
  let frameId = 0;
  let backoff = 1000;
  let reconnectTimer = null;
  let captureTimer = null;
  let cameraSize = '--';
  let cameraFacing = 'environment'; // 'environment' = back, 'user' = front
  let zoom = 1.0;
  let panX = 0.5, panY = 0.5; // crop center in full-frame normalized coords
  const ZOOM_MIN = 1.0, ZOOM_MAX = 4.0, ZOOM_STEP = 0.25;
  let lastLatency = 0;
  let lastJpegBytes = 0;
  let lastQuality = { imgsz: 480, infer_ms: 0, queue_wait_ms: 0, jpeg_bytes: 0 };
  let messageTimes = [];
  const sentAt = new Map();
  let line = [0.15, 0.5, 0.85, 0.5];
  let zone = []; // normalized polygon points [[x,y],...]
  let drawMode = 'none'; // none | line | zone
  let zoneDraft = [];
  let dragging = -1;
  let lockedTrackId = null;
  let panning = false, panPointerId = null, panStartClient = null, panStartCenter = null;
  const activePointers = new Map();
  let pinching = false, pinchStartDist = 0, pinchStartZoom = 1, pinchStartCenter = null, pinchStartPan = null;
  let boxes = [];
  let showHints = false;
  let confirmed = { conf: 0.5, iou: 0.5, mode: 'counting', paused: false, settings_version: 0, portal_available: false, line_norm: null, zone_norm: null };
  let pendingSettingsTimer = null;
  let pendingPatch = {};
  let lineSendTimer = null;
  let lastLineSend = 0;

  const colors = {
    person: '#4d9fff', car: '#ffb24d', bottle: '#54d6a0',
    cup: '#d688ff', chair: '#ff8a8a',
  };

  function clamp01(v) { return Math.min(1, Math.max(0, v)); }
  function cropRect() {
    const s = 1 / zoom;
    const x = clamp01(panX - s / 2); const y = clamp01(panY - s / 2);
    const cx = Math.min(x, 1 - s); const cy = Math.min(y, 1 - s);
    return { x: Math.max(0, cx), y: Math.max(0, cy), w: s, h: s };
  }
  function convertCropNorm(pt, fromCrop, toCrop) {
    const fullX = fromCrop.x + pt[0] * fromCrop.w;
    const fullY = fromCrop.y + pt[1] * fromCrop.h;
    return [(fullX - toCrop.x) / toCrop.w, (fullY - toCrop.y) / toCrop.h];
  }
  function updateZoomUi() {
    const el = document.getElementById('zoom-label');
    if (el) el.textContent = `${zoom.toFixed(2).replace(/\.00$/,'.0').replace(/(\.\d)0$/, '$1')}x`;
    window.__retrolens.zoom = zoom;
  }
  function applyCropChange(oldCrop, newCrop) {
    line = [convertCropNorm([line[0],line[1]], oldCrop, newCrop), convertCropNorm([line[2],line[3]], oldCrop, newCrop)].flat().map(clamp01);
    if (zone && zone.length) zone = zone.map(p => convertCropNorm(p, oldCrop, newCrop).map(clamp01));
    if (zoneDraft && zoneDraft.length) zoneDraft = zoneDraft.map(p => convertCropNorm(p, oldCrop, newCrop).map(clamp01));
  }
  function setZoom(next, silent=false) {
    const nz = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, Math.round(next / ZOOM_STEP) * ZOOM_STEP));
    if (Math.abs(nz - zoom) < 0.001) return;
    const oldCrop = cropRect();
    zoom = nz;
    if (zoom === 1) { panX = 0.5; panY = 0.5; }
    const newCrop = cropRect();
    applyCropChange(oldCrop, newCrop);
    updateZoomUi();
    window.__retrolens.panX = panX; window.__retrolens.panY = panY;
    fit();
    if (!silent) { sendLineThrottled(true); if (zone.length >= 3) sendControl({ cmd: 'set_zone', zone: zone.map(p => [p[0], p[1]]) }); }
    draw();
  }
  function setPan(nx, ny, silent=false) {
    const oldCrop = cropRect();
    panX = nx; panY = ny;
    const newCrop = cropRect();
    panX = newCrop.x + newCrop.w / 2; panY = newCrop.y + newCrop.h / 2;
    window.__retrolens.panX = panX; window.__retrolens.panY = panY;
    if (Math.abs(oldCrop.x-newCrop.x)<0.0001 && Math.abs(oldCrop.y-newCrop.y)<0.0001) { fit(); return; }
    applyCropChange(oldCrop, newCrop);
    fit();
    if (!silent) { sendLineThrottled(true); if (zone.length >= 3) sendControl({ cmd: 'set_zone', zone: zone.map(p => [p[0], p[1]]) }); }
    draw();
  }

  function fit() {
    const vw = video.videoWidth || 1280;
    const vh = video.videoHeight || 720;
    const scale = Math.min(innerWidth / vw, innerHeight / vh);
    const w = Math.max(1, Math.floor(vw * scale));
    const h = Math.max(1, Math.floor(vh * scale));
    const left = Math.floor((innerWidth - w) / 2);
    const top = Math.floor((innerHeight - h) / 2);
    const cr = cropRect();
    const tx = -cr.x * w * zoom;
    const ty = -cr.y * h * zoom;
    for (const el of [video, overlay]) {
      el.style.width = `${w}px`;
      el.style.height = `${h}px`;
      el.style.left = `${left}px`;
      el.style.top = `${top}px`;
      el.style.transformOrigin = '0 0';
      el.style.transform = zoom === 1 && panX === 0.5 && panY === 0.5 ? '' : `translate(${tx}px, ${ty}px) scale(${zoom})`;
    }
    const dpr = Math.min(2, devicePixelRatio || 1);
    overlay.width = Math.floor(w * dpr);
    overlay.height = Math.floor(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cameraSize = `${vw}x${vh}`;
    ui.camera.textContent = cameraSize;
  }

  function isTypingTarget(el) {
    if (!el) return false;
    const tag = (el.tagName || '').toLowerCase();
    return tag === 'input' || tag === 'textarea' || tag === 'select' || el.isContentEditable;
  }

  function setMenu(open) {
    ui.menu.classList.toggle('hidden', !open);
    ui.menuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  function toggleMenu() { setMenu(ui.menu.classList.contains('hidden')); }

  function setHints(next) {
    showHints = next;
    ui.hintBar.classList.toggle('hidden', !showHints);
  }

  function toggleHints() { setHints(!showHints); }

  function applyConfirmedSettings(settings) {
    if (!settings || typeof settings !== 'object') return;
    confirmed = { ...confirmed, ...settings };
    ui.detectValues.textContent = `Conf ${Number(confirmed.conf).toFixed(2)} ? IoU ${Number(confirmed.iou).toFixed(2)}`;
    ui.modeLabel.textContent = String(confirmed.mode || 'counting').toUpperCase();
    if (Array.isArray(confirmed.line_norm) && confirmed.line_norm.length === 4) {
      line = confirmed.line_norm.map(Number);
    }
    if (Array.isArray(confirmed.zone_norm)) {
      zone = confirmed.zone_norm.map((p) => [Number(p[0]), Number(p[1])]);
    } else if (confirmed.zone_norm === null) {
      zone = [];
    }
    window.__retrolens.confirmedLineNorm = confirmed.line_norm;
    window.__retrolens.confirmedZoneNorm = confirmed.zone_norm;
    if (running) setStateLabel(confirmed.paused ? 'PAUSED' : 'COUNTING');
  }

  function updateDetectValues() {
    ui.detectValues.textContent = `Conf ${Number(confirmed.conf).toFixed(2)} ? IoU ${Number(confirmed.iou).toFixed(2)}`;
  }

  function setStateLabel(text) { ui.stateLabel.textContent = text; }

  function updateCameraFacingUi() {
    const label = cameraFacing === 'environment' ? 'Camera: Back' : 'Camera: Front';
    if (ui.flipCameraBtn) ui.flipCameraBtn.textContent = label;
    window.__retrolens.cameraFacing = cameraFacing;
  }

  async function restartCameraStream() {
    const old = video.srcObject;
    if (old) old.getTracks().forEach((track) => track.stop());
    video.srcObject = null;
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 }, facingMode: { ideal: cameraFacing } },
      audio: false,
    });
    video.srcObject = stream;
    try { await video.play(); } catch (e) { console.error('[retrolens] play() after flip failed', e); throw e; }
    fit();
  }

  async function toggleCameraFacing() {
    cameraFacing = cameraFacing === 'environment' ? 'user' : 'environment';
    updateCameraFacingUi();
    if (!running) { ui.status.textContent = cameraFacing === 'environment' ? 'back camera selected' : 'front camera selected'; return; }
    try {
      await restartCameraStream();
      ui.status.textContent = cameraFacing === 'environment' ? 'back camera active' : 'front camera active';
    } catch (err) {
      console.error('[retrolens] flip camera failed', err);
      ui.status.textContent = `camera flip error: ${err.name}`;
    }
  }

  function stopSession(opts = {}) {
    const disconnect = Boolean(opts.disconnect);
    running = false;
    clearInterval(captureTimer);
    clearTimeout(reconnectTimer);
    inFlight = false;
    if (ws) {
      try { ws.close(); } catch (_) {}
    }
    ws = null;
    const stream = video.srcObject;
    if (stream) stream.getTracks().forEach((track) => track.stop());
    video.srcObject = null;
    ui.start.disabled = !token;
    ui.stop.disabled = true;
    ui.dot.classList.remove('on');
    if (disconnect) {
      token = null;
      ui.login.classList.remove('hidden');
      ui.status.textContent = 'disconnected';
      setStateLabel('IDLE');
      ui.start.disabled = true;
    } else {
      ui.status.textContent = 'stopped';
      setStateLabel('STOPPED');
    }
  }

  function connect() {
    if (!running || !token) return;
    clearTimeout(reconnectTimer);
    try { document.cookie = 'ngrok-skip-browser-warning=1; path=/'; } catch (_) {}
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const wsUrl = `${proto}://${location.host}/ws`;
    console.log('[retrolens] ws connect', { url: wsUrl, hasToken: Boolean(token) });
    ws = new WebSocket(wsUrl, [token]);
    ws.binaryType = 'arraybuffer';
    window.__retrolens._ws = ws;
    ui.status.textContent = 'connecting';
    ui.dot.classList.remove('on');
    ws.onopen = () => {
      backoff = 1000;
      ui.status.textContent = 'connected';
      ui.dot.classList.add('on');
      console.log('[retrolens] ws open');
      // Resend last confirmed settings after (re)connect. Server is authoritative.
      sendControl({ cmd: 'get_state' });
      sendControl({ cmd: 'set', settings: { conf: confirmed.conf, iou: confirmed.iou, mode: confirmed.mode, paused: confirmed.paused } });
    };
    ws.onmessage = (event) => {
      let msg;
      try {
        msg = typeof event.data === 'string'
          ? JSON.parse(event.data)
          : JSON.parse(new TextDecoder().decode(event.data));
      } catch (_) { return; }
      if (msg.error) {
        ui.status.textContent = `error: ${msg.error}`;
        if (msg.error === 'control_rate_limited' && pendingFinalLine && pendingFinalLineRetries < 5) {
          const retry = [...pendingFinalLine];
          const delay = 300 * Math.pow(2, pendingFinalLineRetries);
          pendingFinalLineRetries += 1;
          setTimeout(() => {
            if (ws && ws.readyState === WebSocket.OPEN && pendingFinalLine) {
              window.__retrolens.setLineSends += 1;
              sendControl({ cmd: 'set_line', line: retry });
            }
          }, delay);
        }
        return;
      }
      if (ui.status.textContent !== 'connected') {
        const st = ui.status.textContent || '';
        if (st === '' || st.startsWith('ws ') || st.startsWith('error') || st === 'connecting' || st.includes('retry')) {
          ui.status.textContent = 'connected';
        }
        ui.dot.classList.add('on');
      }

      if (msg.settings) applyConfirmedSettings(msg.settings);
      if (pendingFinalLine && lineEq(confirmed.line_norm, pendingFinalLine)) {
        pendingFinalLine = null;
        pendingFinalLineRetries = 0;
      }
      if (msg.type === 'state' || (msg.ack && !('boxes' in msg))) {
        return;
      }

      const sent = sentAt.get(msg.frame_id);
      if (sent !== undefined) {
        lastLatency = Math.round(performance.now() - sent);
        sentAt.delete(msg.frame_id);
      }
      inFlight = false;
      boxes = msg.boxes || [];
      if (msg.quality) lastQuality = { ...lastQuality, ...msg.quality };
      // auto-follow locked target
      if (lockedTrackId !== null && zoom > 1) {
        const lb = boxes.find(b => Number(b.id) === Number(lockedTrackId));
        if (lb && lb.xyxy_normalized) {
          const [x1,y1,x2,y2] = lb.xyxy_normalized;
          const cr = cropRect();
          const targetFullX = cr.x + ((x1+x2)/2) * cr.w;
          const targetFullY = cr.y + ((y1+y2)/2) * cr.h;
          const dx = Math.abs(targetFullX - panX), dy = Math.abs(targetFullY - panY);
          if (dx > 0.01 || dy > 0.01) {
            setPan(targetFullX, targetFullY, true);
            const now = performance.now();
            if (!window.__retrolens._lastFollowResend || now - window.__retrolens._lastFollowResend > 500) {
              window.__retrolens._lastFollowResend = now;
              sendLineThrottled(true);
              if (zone.length >= 3) sendControl({ cmd: 'set_zone', zone: zone.map(p => [p[0], p[1]]) });
            }
          }
        }
      }
      window.__retrolens.lockedTrackId = lockedTrackId;
      updateCounts(msg.counts || {});
      draw();
      window.__retrolens.responses += 1;
      window.__retrolens.person = Number(ui.person.textContent) || 0;
      messageTimes.push(performance.now());
      while (messageTimes.length && performance.now() - messageTimes[0] > 2000) messageTimes.shift();
      const fpsNow = messageTimes.length / 2;
      ui.fps.textContent = `${fpsNow} fps`;
      ui.latency.textContent = `${lastLatency} ms`;
      const jb = lastQuality.jpeg_bytes || lastJpegBytes || 0;
      ui.qualityHud.textContent = `WEB: imgsz ${lastQuality.imgsz||confirmed.imgsz||480} (server) ? infer ${(lastQuality.infer_ms||0).toFixed(1)}ms / rtt ${lastLatency}ms ? jpeg ${(jb/1024).toFixed(1)}KB ? recv ${fpsNow.toFixed(1)}fps`;
    };
    ws.onclose = (event) => {
      const reason = event.reason ? ` ${event.reason}` : '';
      console.warn('[retrolens] ws close', { code: event.code, reason: event.reason, wasClean: event.wasClean });
      ui.dot.classList.remove('on');
      inFlight = false;
      if (event.code === 4401) {
        token = null;
        ui.login.classList.remove('hidden');
        ui.status.textContent = `ws closed ${event.code}${reason || ' session expired'}`;
        return;
      }
      if (running) {
        const retrySec = (backoff / 1000).toFixed(0);
        ui.status.textContent = `ws closed ${event.code}${reason} retry ${retrySec}s`;
        reconnectTimer = setTimeout(connect, backoff);
        backoff = Math.min(10000, backoff * 2);
      } else {
        ui.status.textContent = ui.status.textContent === 'disconnected' ? 'disconnected' : 'stopped';
      }
    };
    ws.onerror = (event) => {
      console.error('[retrolens] ws error', event);
      ui.status.textContent = 'ws error';
      try { ws.close(); } catch (_) {}
    };
  }

  function updateCounts(counts) {
    const now = counts.now || {};
    const total = counts.total_unique || {};
    ui.person.textContent = String(now.person || 0);
    ui.total.textContent = String(total.person || 0);
    const others = Object.keys(total).filter((name) => name !== 'person').slice(0, 5);
    ui.classes.replaceChildren(...others.map((name) => {
      const row = document.createElement('div');
      const label = document.createElement('span');
      const dot = document.createElement('i');
      dot.className = 'dot';
      dot.style.background = colors[name] || '#9fb0c4';
      label.append(dot, document.createTextNode(name));
      const value = document.createElement('b');
      value.textContent = `${now[name] || 0} / ${total[name] || 0}`;
      row.append(label, value);
      return row;
    }));
    ui.line.textContent = `LINE  IN ${counts.line_in || 0}  OUT ${counts.line_out || 0}`;
    if (ui.zone) ui.zone.textContent = `ZONE  IN ${counts.zone_in || 0}  OUT ${counts.zone_out || 0}`;
  }

  function draw() {
    const w = overlay.clientWidth;
    const h = overlay.clientHeight;
    ctx.clearRect(0, 0, w, h);

    // zone
    const drawPoly = (pts, stroke, fill) => {
      if (!pts || pts.length < 2) return;
      ctx.beginPath();
      ctx.moveTo(pts[0][0] * w, pts[0][1] * h);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0] * w, pts[i][1] * h);
      if (pts.length >= 3) ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.stroke();
      for (const [px, py] of pts) {
        ctx.fillStyle = stroke; ctx.beginPath(); ctx.arc(px*w, py*h, 5, 0, Math.PI*2); ctx.fill();
      }
    };
    if (zone && zone.length >= 3) drawPoly(zone, '#43f59b', 'rgba(67,245,155,0.12)');
    if (zoneDraft && zoneDraft.length) drawPoly(zoneDraft, '#ffd166', 'rgba(255,209,102,0.10)');

    // boxes
    for (const box of boxes) {
      const [x1, y1, x2, y2] = box.xyxy_normalized || [];
      if (x1 === undefined) continue;
      const color = colors[box.cls] || '#66e0ff';
      const isLocked = lockedTrackId !== null && Number(box.id) === Number(lockedTrackId);
      ctx.strokeStyle = isLocked ? '#ffd166' : color;
      ctx.lineWidth = isLocked ? 4 : 2;
      ctx.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
      if (isLocked) {
        ctx.fillStyle = 'rgba(255,209,102,0.18)';
        ctx.fillRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
      }
      const pausedTag = confirmed.paused ? ' [PAUSED]' : '';
      const label = `${box.cls} #${box.id} ${box.conf.toFixed(2)}${pausedTag}`;
      ctx.font = '12px system-ui, sans-serif';
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = color;
      ctx.fillRect(x1 * w, Math.max(0, y1 * h - 15), tw + 8, 15);
      ctx.fillStyle = '#081018';
      ctx.fillText(label, x1 * w + 4, Math.max(11, y1 * h - 3));
    }

    // line
    ctx.strokeStyle = '#ff5b5b';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(line[0] * w, line[1] * h);
    ctx.lineTo(line[2] * w, line[3] * h);
    ctx.stroke();
    for (let i = 0; i < 2; i++) {
      ctx.fillStyle = '#ff5b5b';
      ctx.beginPath();
      ctx.arc(line[i * 2] * w, line[i * 2 + 1] * h, 8, 0, Math.PI * 2);
      ctx.fill();
    }

    if (confirmed.paused) {
      ctx.fillStyle = 'rgba(0,0,0,0.35)';
      ctx.fillRect(0, 0, w, 36);
      ctx.fillStyle = '#ffd166';
      ctx.font = 'bold 20px system-ui, sans-serif';
      ctx.fillText('PAUSED', 12, 26);
    }
    if (lockedTrackId !== null) {
      const locked = boxes.find(b => Number(b.id) === Number(lockedTrackId));
      const label = locked ? `TARGET #${lockedTrackId} ${locked.cls}` : `TARGET #${lockedTrackId} lost`;
      ctx.fillStyle = 'rgba(0,0,0,0.45)';
      ctx.fillRect(w - 260, 0, 260, 34);
      ctx.fillStyle = locked ? '#ffd166' : '#ff5b5b';
      ctx.font = 'bold 16px system-ui, sans-serif';
      ctx.fillText(label, w - 250, 23);
    }

    window.__retrolens.painted = true;
  }

  function capture() {
    if (!running || !ws || ws.readyState !== WebSocket.OPEN || inFlight) return;
    if (confirmed.paused) { inFlight = false; return; }
    if (video.readyState < 2 || !video.videoWidth) return;
    const vw = video.videoWidth, vh = video.videoHeight;
    const cr = cropRect();
    const sx = cr.x * vw, sy = cr.y * vh, sw = cr.w * vw, sh = cr.h * vh;
    const scale = SEND_WIDTH / sw;
    offscreen.width = SEND_WIDTH;
    offscreen.height = Math.max(1, Math.round(sh * scale));
    offctx.drawImage(video, sx, sy, sw, sh, 0, 0, offscreen.width, offscreen.height);
    const dataUrl = offscreen.toDataURL('image/jpeg', 0.7);
    const binary = atob(dataUrl.split(',')[1]);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    frameId += 1;
    sentAt.set(frameId, performance.now());
    if (sentAt.size > 40) sentAt.delete(sentAt.keys().next().value);
    inFlight = true;
    lastJpegBytes = bytes.length;
    window.__retrolens.sent += 1;
    ws.send(bytes);
  }

  function sendControl(command) {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(command));
  }

  function pointerPos(event) {
    const rect = overlay.getBoundingClientRect();
    return [
      Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
      Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
    ];
  }

  let pendingFinalLine = null;
  let pendingFinalLineRetries = 0;
  const lineEq = (a,b,eps=0.002) => Array.isArray(a)&&Array.isArray(b)&&a.length===4&&b.length===4&&a.every((v,i)=>Math.abs(v-b[i])<=eps);
  window.__retrolens._pendingFinalLine = () => pendingFinalLine;
  window.__retrolens._setPendingFinalLine = (v) => { pendingFinalLine = v; pendingFinalLineRetries = 0; };
  function sendLineThrottled(final) {
    const now = performance.now();
    const doSend = (isFinal) => {
      window.__retrolens.setLineSends += 1;
      if (isFinal) { pendingFinalLine = [...line]; pendingFinalLineRetries = 0; }
      sendControl({ cmd: 'set_line', line: [...line] });
    };
    if (final) {
      clearTimeout(lineSendTimer);
      lineSendTimer = null;
      lastLineSend = now;
      doSend(true);
      return;
    }
    const elapsed = now - lastLineSend;
    if (elapsed >= 250) { // ~4/s to stay under control rate limit
      lastLineSend = now;
      doSend(false);
    } else if (!lineSendTimer) {
      lineSendTimer = setTimeout(() => {
        lineSendTimer = null;
        lastLineSend = performance.now();
        doSend(false);
      }, 250 - elapsed);
    }
  }

  overlay.addEventListener('pointerdown', (event) => {
    activePointers.set(event.pointerId, {x:event.clientX, y:event.clientY});
    if (activePointers.size === 2) {
      const pts = [...activePointers.values()];
      pinchStartDist = Math.hypot(pts[0].x-pts[1].x, pts[0].y-pts[1].y);
      pinchStartZoom = zoom;
      pinchStartCenter = { x: (pts[0].x+pts[1].x)/2, y: (pts[0].y+pts[1].y)/2 };
      pinchStartPan = { x: panX, y: panY };
      pinching = true; panning = false; dragging = -1;
      return;
    }
    if (pinching) return;
    const [x, y] = pointerPos(event);
    const rect = overlay.getBoundingClientRect();
    if (drawMode === 'zone') {
      event.preventDefault();
      // close polygon if clicking near first point and enough points
      if (zoneDraft.length >= 3) {
        const [fx, fy] = zoneDraft[0];
        const dx = (x - fx) * rect.width;
        const dy = (y - fy) * rect.height;
        if (Math.hypot(dx, dy) < 20) {
          zone = zoneDraft.slice();
          sendControl({ cmd: 'set_zone', zone: zone.map(p => [p[0], p[1]]) });
          zoneDraft = [];
          drawMode = 'none';
          draw();
          return;
        }
      }
      if (zoneDraft.length < 8) {
        zoneDraft.push([x, y]);
        draw();
      }
      return;
    }
    if (drawMode === 'line') {
      event.preventDefault();
      dragging = 2; // drawing new line
      line[0] = x; line[1] = y; line[2] = x; line[3] = y;
      overlay.setPointerCapture(event.pointerId);
      draw();
      return;
    }
    // normal mode: drag endpoints or near line
    for (let i = 0; i < 2; i++) {
      const px = line[i * 2] * rect.width;
      const py = line[i * 2 + 1] * rect.height;
      const dx = event.clientX - rect.left - px;
      const dy = event.clientY - rect.top - py;
      if (Math.hypot(dx, dy) < 24) { dragging = i; overlay.setPointerCapture(event.pointerId); return; }
    }
    // tap box to lock target
    const hit = boxes.find(b => { const a=b.xyxy_normalized||[]; return a.length===4 && x>=a[0]&&x<=a[2]&&y>=a[1]&&y<=a[3]; });
    if (hit) {
      lockedTrackId = (lockedTrackId !== null && Number(lockedTrackId) === Number(hit.id)) ? null : Number(hit.id);
      window.__retrolens.lockedTrackId = lockedTrackId;
      draw();
      return;
    }
    if (lockedTrackId !== null) { lockedTrackId = null; window.__retrolens.lockedTrackId = null; draw(); }
    if (zoom > 1) {
      panning = true; panPointerId = event.pointerId;
      panStartClient = [event.clientX, event.clientY];
      panStartCenter = [panX, panY];
      overlay.setPointerCapture(event.pointerId);
    }
  });
  overlay.addEventListener('pointermove', (event) => {
    if (activePointers.has(event.pointerId)) activePointers.set(event.pointerId, {x:event.clientX, y:event.clientY});
    if (pinching && activePointers.size >= 2) {
      const pts = [...activePointers.values()].slice(0,2);
      const dist = Math.hypot(pts[0].x-pts[1].x, pts[0].y-pts[1].y);
      if (pinchStartDist > 0) setZoom(pinchStartZoom * (dist / pinchStartDist), true);
      const mid = { x: (pts[0].x+pts[1].x)/2, y: (pts[0].y+pts[1].y)/2 };
      const w = overlay.clientWidth * zoom; const h = overlay.clientHeight * zoom;
      if (w > 0 && h > 0) setPan(pinchStartPan.x - (mid.x-pinchStartCenter.x)/w, pinchStartPan.y - (mid.y-pinchStartCenter.y)/h, true);
      return;
    }
    if (panning && event.pointerId === panPointerId) {
      const dx = event.clientX - panStartClient[0];
      const dy = event.clientY - panStartClient[1];
      const w = overlay.clientWidth * zoom;
      const h = overlay.clientHeight * zoom;
      setPan(panStartCenter[0] - dx / w, panStartCenter[1] - dy / h);
      return;
    }
    const [x, y] = pointerPos(event);
    if (dragging === 2) {
      line[2] = x; line[3] = y;
      draw();
      sendLineThrottled(false);
      return;
    }
    if (dragging < 0) return;
    line[dragging * 2] = x;
    line[dragging * 2 + 1] = y;
    draw();
    sendLineThrottled(false);
  });
  overlay.addEventListener('pointercancel', (event) => { activePointers.delete(event.pointerId); if (activePointers.size < 2) pinching = false; if (panning && event.pointerId === panPointerId) { panning=false; panPointerId=null; } if (dragging>=0) { dragging=-1; } });
  overlay.addEventListener('pointerup', (event) => {
    activePointers.delete(event.pointerId);
    if (pinching && activePointers.size < 2) { pinching = false; sendLineThrottled(true); if (zone.length>=3) sendControl({cmd:'set_zone',zone:zone.map(p=>[p[0],p[1]])}); return; }
    if (panning && event.pointerId === panPointerId) {
      panning = false; panPointerId = null;
      try { overlay.releasePointerCapture(event.pointerId); } catch (_) {}
      return;
    }
    if (dragging < 0) return;
    const wasDrawing = dragging === 2;
    dragging = -1;
    try { overlay.releasePointerCapture(event.pointerId); } catch (_) {}
    if (wasDrawing) drawMode = 'none';
    sendLineThrottled(true);
  });

  ui.start.addEventListener('click', async () => {
    if (running) return;
    if (!token) {
      ui.login.classList.remove('hidden');
      ui.status.textContent = 'log in first';
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 }, facingMode: { ideal: cameraFacing } },
        audio: false,
      });
      video.srcObject = stream;
      console.log('[retrolens] stream attached', {
        readyState: video.readyState, videoWidth: video.videoWidth, videoHeight: video.videoHeight,
      });
      video.onloadedmetadata = () => console.log('[retrolens] loadedmetadata', {
        readyState: video.readyState, videoWidth: video.videoWidth, videoHeight: video.videoHeight,
      });
      try {
        await video.play();
      } catch (playErr) {
        console.error('[retrolens] video.play() rejected', playErr);
        throw playErr;
      }
      console.log('[retrolens] playing', {
        readyState: video.readyState, videoWidth: video.videoWidth, videoHeight: video.videoHeight,
      });
      fit();
      running = true;
      ui.start.disabled = true;
      ui.stop.disabled = false;
      setStateLabel('COUNTING');
      connect();
      clearInterval(captureTimer);
      captureTimer = setInterval(capture, Math.round(1000 / TARGET_FPS));
    } catch (err) {
      console.error('[retrolens] start failed', err);
      ui.status.textContent = `camera error: ${err.name}`;
    }
  });

  ui.stop.addEventListener('click', () => stopSession({ disconnect: false }));

  ui.loginBtn.addEventListener('click', async () => {
    ui.status.textContent = 'logging in';
    try {
      const response = await fetch('/auth/token', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'ngrok-skip-browser-warning': 'true',
        },
        body: JSON.stringify({ password: ui.password.value }),
      });
      if (!response.ok) throw new Error('invalid password');
      token = (await response.json()).token;
      ui.password.value = '';
      ui.login.classList.add('hidden');
      ui.status.textContent = token ? 'authenticated' : 'disconnected';
      ui.start.disabled = !token;
      if (token) setStateLabel('READY');
      if (running) connect();
    } catch (err) {
      ui.status.textContent = 'login failed';
    }
  });

  function scheduleSettingsPatch(patch) {
    pendingPatch = { ...pendingPatch, ...patch };
    clearTimeout(pendingSettingsTimer);
    pendingSettingsTimer = setTimeout(() => {
      const toSend = { ...pendingPatch };
      pendingPatch = {};
      sendControl({ cmd: 'set', settings: toSend });
    }, 150);
  }

  function nudgeSetting(key, delta) {
    // No local guessing in UI: compute target from last confirmed + any pending delta, send debounced.
    const base = Number((pendingPatch[key] ?? confirmed[key]) ?? 0.5);
    const next = Math.max(0.01, Math.min(0.99, +(base + delta).toFixed(2)));
    scheduleSettingsPatch({ [key]: next });
  }

  function screenshotName() {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    return `retrolens-${d.getFullYear()}${pad(d.getMonth()+1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}.png`;
  }

  async function saveScreenshot() {
    const testCanvas = window.__retrolens && window.__retrolens._testShotCanvas;
    if (!testCanvas && (!video.srcObject || !video.videoWidth)) {
      ui.status.textContent = 'screenshot unavailable: camera stopped';
      return;
    }
    const w = testCanvas ? testCanvas.width : (video.videoWidth || overlay.width);
    const h = testCanvas ? testCanvas.height : (video.videoHeight || overlay.height);
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const cx = c.getContext('2d');
    if (testCanvas) {
      cx.drawImage(testCanvas, 0, 0, w, h);
    } else {
      cx.drawImage(video, 0, 0, w, h);
      cx.drawImage(overlay, 0, 0, w, h); // overlay at same resolution
    }
    const name = screenshotName();
    c.toBlob(async (blob) => {
      if (!blob) { ui.status.textContent = 'screenshot failed'; return; }
      const file = new File([blob], name, { type: 'image/png' });
      const coarse = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
      if (coarse && navigator.canShare && navigator.canShare({ files: [file] }) && navigator.share) {
        try {
          await navigator.share({ files: [file], title: 'Retrolens screenshot' });
          ui.status.textContent = 'screenshot shared/saved';
          return;
        } catch (e) {
          // share cancelled or rejected (e.g. iOS lack of user activation) - fall back to download
        }
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.download = name;
      a.href = url;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      ui.status.textContent = 'screenshot saved (iPhone: if opened in tab, long-press/Share)';
    }, 'image/png');
  }

  let pseudoFullscreen = false;
  function isFullscreen() { return Boolean(document.fullscreenElement) || pseudoFullscreen; }
  function syncFullscreenUi() {
    const on = isFullscreen();
    document.body.classList.toggle('pseudo-fullscreen', pseudoFullscreen);
    if (on) ui.status.textContent = 'fullscreen on';
    setTimeout(fit, 50);
  }
  async function toggleFullscreen() {
    try {
      if (!isFullscreen()) {
        const el = document.documentElement;
        if (el.requestFullscreen) await el.requestFullscreen();
        else if (el.webkitRequestFullscreen) el.webkitRequestFullscreen();
        else { pseudoFullscreen = true; syncFullscreenUi(); ui.status.textContent = 'fullscreen fallback (pseudo)'; return; }
      } else {
        if (pseudoFullscreen) { pseudoFullscreen = false; syncFullscreenUi(); ui.status.textContent = 'fullscreen off'; return; }
        if (document.exitFullscreen) await document.exitFullscreen();
        else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
      }
    } catch (e) {
      pseudoFullscreen = !pseudoFullscreen;
      syncFullscreenUi();
    }
  }
  document.addEventListener('fullscreenchange', () => { pseudoFullscreen = false; syncFullscreenUi(); });
  document.addEventListener('webkitfullscreenchange', () => { pseudoFullscreen = false; syncFullscreenUi(); });

  function handleAction(action) {
    if (action === 'reset') { sendControl({ cmd: 'reset' }); return; }
    if (action === 'conf_down') { nudgeSetting('conf', -0.05); return; }
    if (action === 'conf_up') { nudgeSetting('conf', 0.05); return; }
    if (action === 'iou_down') { nudgeSetting('iou', -0.05); return; }
    if (action === 'iou_up') { nudgeSetting('iou', 0.05); return; }
    if (action === 'disconnect') { stopSession({ disconnect: true }); setMenu(false); return; }
    if (action === 'mode_counting') { sendControl({ cmd: 'set', settings: { mode: 'counting' } }); return; }
    if (action === 'mode_portal' || action === 'mode_both') { ui.status.textContent = 'Portal/Both unavailable on web'; return; }
    if (action === 'pause_toggle') { sendControl({ cmd: 'set', settings: { paused: !confirmed.paused } }); return; }
    if (action === 'draw_line') { drawMode = drawMode === 'line' ? 'none' : 'line'; zoneDraft = []; draw(); return; }
    if (action === 'draw_zone') { drawMode = drawMode === 'zone' ? 'none' : 'zone'; zoneDraft = []; draw(); return; }
    if (action === 'clear_line') { line = [0.15,0.5,0.85,0.5]; sendControl({ cmd: 'clear_line' }); draw(); return; }
    if (action === 'clear_zone') { zone = []; zoneDraft = []; sendControl({ cmd: 'clear_zone' }); draw(); return; }
    if (action === 'undo_zone_point') { if (zoneDraft.length) { zoneDraft.pop(); draw(); } return; }
    if (action === 'screenshot') { saveScreenshot(); return; }
    if (action === 'fullscreen') { toggleFullscreen(); return; }
    if (action === 'flip_camera') { toggleCameraFacing(); return; }
    if (action === 'zoom_in') { setZoom(zoom + ZOOM_STEP); return; }
    if (action === 'zoom_out') { setZoom(zoom - ZOOM_STEP); return; }
    if (action === 'zoom_reset') { setZoom(1.0); return; }
    console.info('[retrolens] action not implemented yet', action);
  }

  ui.reset.addEventListener('click', () => handleAction('reset'));
  ui.confDown.addEventListener('click', () => handleAction('conf_down'));
  ui.confUp.addEventListener('click', () => handleAction('conf_up'));
  ui.menuBtn.addEventListener('click', toggleMenu);
  ui.menuClose.addEventListener('click', () => setMenu(false));
  ui.menu.addEventListener('click', (event) => {
    const btn = event.target.closest('[data-action]');
    if (!btn || btn.disabled) return;
    handleAction(btn.dataset.action);
  });

  addEventListener('keydown', (event) => {
    if (isTypingTarget(event.target)) return;
    if (event.key === 'Tab') {
      event.preventDefault();
      toggleMenu();
      return;
    }
    const k = (event.key || "").toLowerCase();
    if (k === 'h') { toggleHints(); return; }
    if (k === 'q') { if (confirm('Disconnect session?')) handleAction('disconnect'); return; }
    if (k === 'm') { ui.status.textContent = 'Portal/Both unavailable on web; mode remains COUNTING'; return; }
    if (k === 'r') { handleAction('reset'); return; }
    if (k === '+' || k === '=') { handleAction('conf_up'); return; }
    if (k === '-' || k === '_') { handleAction('conf_down'); return; }
    if (k === '[' || k === '{') { handleAction('iou_down'); return; }
    if (k === ']' || k === '}') { handleAction('iou_up'); return; }
    if (k === 'p') { event.preventDefault(); handleAction('pause_toggle'); return; }
    if (k === 'l') { handleAction('draw_line'); return; }
    if (k === 'z') { handleAction('draw_zone'); return; }
    if (k === 's') { handleAction('screenshot'); return; }
    if (k === 'w') { handleAction('fullscreen'); return; }
    if (k === 'escape' || event.key === 'Escape') { if (drawMode !== 'none') { drawMode='none'; zoneDraft=[]; draw(); return; } if (lockedTrackId !== null) { lockedTrackId=null; window.__retrolens.lockedTrackId=null; draw(); return; } setMenu(false); return; }
    // F filter is portal-phase; C/X local-only for now.
  });

  addEventListener('resize', fit);
  const stage = document.getElementById('stage');
  if (stage) stage.addEventListener('wheel', (e) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP;
    setZoom(zoom + delta);
  }, { passive: false });
  updateDetectValues();
  fit();
  window.__retrolens.setZoom = setZoom;
  window.__retrolens.setPan = setPan;
  window.__retrolens.getPan = () => ({panX, panY});
  window.__retrolens.panX = panX; window.__retrolens.panY = panY;
})();
