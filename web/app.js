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
  };

  const TARGET_FPS = 12;
  const SEND_WIDTH = 640;
  let token = null;

  window.__retrolens = { responses: 0, sent: 0, person: 0, painted: false };

  let ws = null;
  let running = false;
  let inFlight = false;
  let frameId = 0;
  let backoff = 1000;
  let reconnectTimer = null;
  let captureTimer = null;
  let cameraSize = '--';
  let lastLatency = 0;
  let messageTimes = [];
  const sentAt = new Map();
  let line = [0.15, 0.5, 0.85, 0.5];
  let dragging = -1;
  let boxes = [];
  let showHints = false;
  let confirmed = { conf: 0.5, iou: 0.5, mode: 'counting', paused: false, settings_version: 0, portal_available: false };
  let pendingSettingsTimer = null;
  let pendingPatch = {};

  const colors = {
    person: '#4d9fff', car: '#ffb24d', bottle: '#54d6a0',
    cup: '#d688ff', chair: '#ff8a8a',
  };

  function fit() {
    const vw = video.videoWidth || 1280;
    const vh = video.videoHeight || 720;
    const scale = Math.min(innerWidth / vw, innerHeight / vh);
    const w = Math.max(1, Math.floor(vw * scale));
    const h = Math.max(1, Math.floor(vh * scale));
    const left = Math.floor((innerWidth - w) / 2);
    const top = Math.floor((innerHeight - h) / 2);
    for (const el of [video, overlay]) {
      el.style.width = `${w}px`;
      el.style.height = `${h}px`;
      el.style.left = `${left}px`;
      el.style.top = `${top}px`;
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
  }

  function updateDetectValues() {
    ui.detectValues.textContent = `Conf ${Number(confirmed.conf).toFixed(2)} ? IoU ${Number(confirmed.iou).toFixed(2)}`;
  }

  function setStateLabel(text) { ui.stateLabel.textContent = text; }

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
      if (msg.error) { ui.status.textContent = `error: ${msg.error}`; return; }
      if (ui.status.textContent !== 'connected') {
        ui.status.textContent = 'connected';
        ui.dot.classList.add('on');
      }

      if (msg.settings) applyConfirmedSettings(msg.settings);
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
      updateCounts(msg.counts || {});
      draw();
      window.__retrolens.responses += 1;
      window.__retrolens.person = Number(ui.person.textContent) || 0;
      messageTimes.push(performance.now());
      while (messageTimes.length && performance.now() - messageTimes[0] > 2000) messageTimes.shift();
      ui.fps.textContent = `${messageTimes.length / 2} fps`;
      ui.latency.textContent = `${lastLatency} ms`;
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
  }

  function draw() {
    const w = overlay.clientWidth;
    const h = overlay.clientHeight;
    ctx.clearRect(0, 0, w, h);
    for (const box of boxes) {
      const [x1, y1, x2, y2] = box.xyxy_normalized || [];
      if (x1 === undefined) continue;
      const color = colors[box.cls] || '#66e0ff';
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
      const label = `${box.cls} #${box.id} ${box.conf.toFixed(2)}`;
      ctx.font = '12px system-ui, sans-serif';
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = color;
      ctx.fillRect(x1 * w, Math.max(0, y1 * h - 15), tw + 8, 15);
      ctx.fillStyle = '#081018';
      ctx.fillText(label, x1 * w + 4, Math.max(11, y1 * h - 3));
    }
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
    window.__retrolens.painted = true;
  }

  function capture() {
    if (!running || !ws || ws.readyState !== WebSocket.OPEN || inFlight) return;
    if (video.readyState < 2 || !video.videoWidth) return;
    const scale = SEND_WIDTH / video.videoWidth;
    offscreen.width = SEND_WIDTH;
    offscreen.height = Math.max(1, Math.round(video.videoHeight * scale));
    offctx.drawImage(video, 0, 0, offscreen.width, offscreen.height);
    const dataUrl = offscreen.toDataURL('image/jpeg', 0.7);
    const binary = atob(dataUrl.split(',')[1]);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    frameId += 1;
    sentAt.set(frameId, performance.now());
    if (sentAt.size > 40) sentAt.delete(sentAt.keys().next().value);
    inFlight = true;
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

  overlay.addEventListener('pointerdown', (event) => {
    const [x, y] = pointerPos(event);
    const rect = overlay.getBoundingClientRect();
    for (let i = 0; i < 2; i++) {
      const px = line[i * 2] * rect.width;
      const py = line[i * 2 + 1] * rect.height;
      const dx = event.clientX - rect.left - px;
      const dy = event.clientY - rect.top - py;
      if (Math.hypot(dx, dy) < 24) { dragging = i; overlay.setPointerCapture(event.pointerId); return; }
    }
    if (Math.abs(y - (line[1] + line[3]) / 2) < 0.08) {
      dragging = 0; overlay.setPointerCapture(event.pointerId);
      line[0] = x; line[1] = y; line[2] = x + 0.6; line[3] = y;
    }
  });
  overlay.addEventListener('pointermove', (event) => {
    if (dragging < 0) return;
    const [x, y] = pointerPos(event);
    line[dragging * 2] = x;
    line[dragging * 2 + 1] = y;
    draw();
  });
  overlay.addEventListener('pointerup', (event) => {
    if (dragging < 0) return;
    dragging = -1;
    try { overlay.releasePointerCapture(event.pointerId); } catch (_) {}
    sendControl({ cmd: 'set_line', line });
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
        video: { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } },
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

  function handleAction(action) {
    if (action === 'reset') { sendControl({ cmd: 'reset' }); return; }
    if (action === 'conf_down') { nudgeSetting('conf', -0.05); return; }
    if (action === 'conf_up') { nudgeSetting('conf', 0.05); return; }
    if (action === 'iou_down') { nudgeSetting('iou', -0.05); return; }
    if (action === 'iou_up') { nudgeSetting('iou', 0.05); return; }
    if (action === 'disconnect') { stopSession({ disconnect: true }); setMenu(false); return; }
    if (action === 'mode_counting') { sendControl({ cmd: 'set', settings: { mode: 'counting' } }); return; }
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
    if (k === 'm') { handleAction('mode_counting'); return; }
    if (k === 'r') { handleAction('reset'); return; }
    if (k === '+' || k === '=') { handleAction('conf_up'); return; }
    if (k === '-' || k === '_') { handleAction('conf_down'); return; }
    if (k === '[' || k === '{') { handleAction('iou_down'); return; }
    if (k === ']' || k === '}') { handleAction('iou_up'); return; }
    if (k === 'escape' || event.key === 'Escape') { setMenu(false); return; }
    // L Z S W F are later phases.
  });

  addEventListener('resize', fit);
  updateDetectValues();
  fit();
})();
