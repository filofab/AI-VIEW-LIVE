/* AI VIEW LIVE - phone app.
 *
 * The phone shows its own camera (sharp, no network delay) and draws the
 * interface on top. Each camera frame is also sent to the PC; the answer is
 * the analysis of that frame (objects, vehicle cards, areas to blur, counters).
 * The picture is shown a little late (about the PC round trip), so every frame
 * is drawn together with *its own* analysis: boxes and blur stay glued to what
 * they belong to. Between analysed frames boxes are interpolated.
 * The canvas is also what gets recorded (MediaRecorder), so the saved video is
 * exactly what you see, blur included.
 */
'use strict';

const CFG = window.CFG;
const K = new URLSearchParams(location.search).get('k') || '';
const Q = 'k=' + encodeURIComponent(K);
const $ = (id) => document.getElementById(id);
const stage = $('stage');
const ctx = stage.getContext('2d');
const cam = $('cam');
const SESSION = Math.random().toString(36).slice(2, 10);

const COL = { vehicle: '#43d6ff', person: '#ffa043', animal: '#7dff9a', street: '#ff4d5e', object: '#c58bff' };
const RED = '#ff3b4a', TXT = '#e8eef2', DIM = 'rgba(214,226,232,0.55)', FAINT = 'rgba(214,226,232,0.28)';
const PANEL = 'rgba(5,8,12,0.74)', EDGE = 'rgba(255,255,255,0.16)', GOOD = '#7dff9a', WARN = '#ffd166';
const FONT = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace';
const LIGHT_COL = { ROSSO: '#ff4d5e', GIALLO: '#ffd166', VERDE: '#7dff9a' };
const LAYOUTS = { v: [1080, 1920], h: [1920, 1080] };
const VIDEO_TOP_V = 262;      // vertical layout: header height, then a square video
const CARD_HEAD = 46, CARD_ROW = 34;
const SCENE_IT = { interior: 'ABITACOLO', road: 'STRADA', street: 'CITTÀ', home: 'INTERNO' };
const MAX_BUFFER = 14;        // camera frames kept while waiting for the PC

// ------------------------------------------------------------------ state
let stream = null, devices = [], started = false;
const frames = [];            // {n, t, img, w, h}
const results = new Map();    // n -> {d, at}
let nextN = 1, inflight = 0, lastSent = -1e9;
const lat = [];
let delay = 180;
let sentN = 0, rateUp = 0, lastRateAt = 0, gotN = 0, rateDn = 0;
let lastResult = null, lastResultAt = -1e9;
let cloudWant = null, cloudWantAt = 0, cloudSt = '';  // CLOUD button: pending choice, last PC state
let layoutPref = localStorage.getItem('aiview-layout') || 'auto';
let layout = null, layoutLocked = false;
let hudOn = true;
let recorder = null, recChunks = [], recStart = 0, recBlob = null, recMime = '';
let gps = null, gpsErr = null, lastGpsPost = 0;
let gallery = [], galleryV = -1, galleryBusy = false, galleryNewId = 0, galleryNewAt = 0;
const imgCache = new Map();
const tracks = new Map();     // per object id: smoothed box, animation state
const shownNum = {};          // animated counters
let wake = null, prevNow = 0, camFps = 0, camN = 0, camRateAt = 0;

// ---------------------------------------------------------------- helpers
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const ease = (x) => 1 - Math.pow(1 - clamp(x, 0, 1), 3);
const pad = (n, w = 3) => String(Math.max(0, Math.round(n))).padStart(w, '0');
const area = (b) => (b[2] - b[0]) * (b[3] - b[1]);

function toast(msg, ms = 2200) {
  const t = $('toast');
  t.textContent = msg;
  t.classList.add('on');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove('on'), ms);
}

function font(size, weight = 500) { ctx.font = `${weight} ${size}px ${FONT}`; }
function text(s, x, y, size, color = TXT, weight = 500, align = 'left') {
  font(size, weight);
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = 'alphabetic';
  ctx.fillText(s, x, y);
}
function tw(s, size, weight = 500) { font(size, weight); return ctx.measureText(s).width; }

function panel(x, y, w, h, title, accent = RED) {
  ctx.fillStyle = PANEL;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = EDGE;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x + 0.75, y + 0.75, w - 1.5, h - 1.5);
  ctx.strokeStyle = accent;
  ctx.lineWidth = 3;
  const c = 14;
  ctx.beginPath();
  ctx.moveTo(x, y + c); ctx.lineTo(x, y); ctx.lineTo(x + c, y);
  ctx.moveTo(x + w - c, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - c);
  ctx.stroke();
  if (title) {
    text(title, x + 18, y + 31, 21, accent, 700);
    ctx.fillStyle = EDGE;
    ctx.fillRect(x + 18, y + 42, w - 36, 1);
  }
}

function bar(x, y, w, h, frac, color) {
  ctx.fillStyle = 'rgba(255,255,255,0.10)';
  ctx.fillRect(x, y, w, h);
  const segs = 12, gap = 2, sw = (w - gap * (segs - 1)) / segs;
  const on = Math.round(clamp(frac || 0, 0, 1) * segs);
  ctx.fillStyle = color;
  for (let i = 0; i < on; i++) ctx.fillRect(x + i * (sw + gap), y, sw, h);
}

function animNum(key, target) {
  if (target == null) return null;
  let v = shownNum[key];
  if (v == null || Math.abs(target - v) > 500) v = target;
  else if (v !== target) v += Math.sign(target - v) * Math.max(1, Math.abs(target - v) * 0.15);
  if (Math.abs(target - v) < 0.5) v = target;
  shownNum[key] = v;
  return Math.round(v);
}

function stamp() {
  const d = new Date(), p = (x) => String(x).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

// ----------------------------------------------------------------- layout
function wantedLayout() {
  if (layoutPref === 'v' || layoutPref === 'h') return layoutPref;
  return innerHeight > innerWidth ? 'v' : 'h';
}

function applyLayout() {
  const want = wantedLayout();
  if (want !== layout && !layoutLocked) {
    layout = want;
    [stage.width, stage.height] = LAYOUTS[layout];
    for (const s of tracks.values()) s.card = null;
  }
  const W = stage.width, H = stage.height;
  const k = Math.min(innerWidth / W, innerHeight / H);
  const w = Math.round(W * k), h = Math.round(H * k);
  if (stage._w !== w || stage._h !== h) {
    stage._w = w; stage._h = h;
    Object.assign(stage.style, { width: w + 'px', height: h + 'px',
      left: Math.round((innerWidth - w) / 2) + 'px', top: Math.round((innerHeight - h) / 2) + 'px' });
  }
}

// where the camera picture goes on the canvas, and which part of it ("cover")
function videoRect(f) {
  const W = stage.width;
  const r = layout === 'v' ? { dx: 0, dy: VIDEO_TOP_V, dw: W, dh: W } : { dx: 0, dy: 0, dw: W, dh: stage.height };
  const k = Math.max(r.dw / f.w, r.dh / f.h);
  r.k = k;
  r.sw = r.dw / k; r.sh = r.dh / k;
  r.sx = (f.w - r.sw) / 2; r.sy = (f.h - r.sh) / 2;
  r.fw = f.w; r.fh = f.h;
  return r;
}

function mapBox(b, V) {  // normalised frame box -> canvas pixels
  return [V.dx + (b[0] * V.fw - V.sx) * V.k, V.dy + (b[1] * V.fh - V.sy) * V.k,
          V.dx + (b[2] * V.fw - V.sx) * V.k, V.dy + (b[3] * V.fh - V.sy) * V.k];
}

// ----------------------------------------------------------------- camera
async function openCamera() {
  if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("La fotocamera funziona solo con l'indirizzo https:// che il PC stampa all'avvio (Tailscale).");
  }
  if (stream) stream.getTracks().forEach((t) => t.stop());
  const want = { width: { ideal: CFG.width }, height: { ideal: CFG.height }, frameRate: { ideal: CFG.fps } };
  const saved = localStorage.getItem('aiview-cam');
  if (saved) want.deviceId = { exact: saved }; else want.facingMode = { ideal: 'environment' };
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: want });
  } catch (e) {
    if (saved) { localStorage.removeItem('aiview-cam'); return openCamera(); }
    throw e;
  }
  cam.srcObject = stream;
  try { await cam.play(); } catch (e) { /* autoplay of a muted inline video is allowed */ }
  try { devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput'); } catch (e) { devices = []; }
}

function camError(e) {
  if (e && e.name === 'NotAllowedError') {
    return 'Accesso alla fotocamera negato. Consentilo in Impostazioni › App › Safari › Fotocamera, poi ricarica.';
  }
  return (e && e.message) || ('Fotocamera non disponibile (' + (e && e.name) + ')');
}

function camLabel() {
  const tr = stream && stream.getVideoTracks()[0];
  const l = ((tr && tr.label) || 'CAMERA').toUpperCase();
  return l.length > 22 ? l.slice(0, 22) : l;
}

const ring = [];
let ringI = 0;
function snapCanvas(w, h) {  // fallback when createImageBitmap(video) is not available
  let c = ring[ringI];
  if (!c) c = ring[ringI] = document.createElement('canvas');
  ringI = (ringI + 1) % (MAX_BUFFER + 4);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  c.getContext('2d').drawImage(cam, 0, 0, w, h);
  return c;
}

const rvfc = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;
let lastCamT = 0, bitmapOk = typeof createImageBitmap === 'function';
function captureLoop() {
  if (rvfc) cam.requestVideoFrameCallback(onCamFrame);
  else requestAnimationFrame((t) => onCamFrame(t, null));
}

async function onCamFrame(now) {
  captureLoop();
  if (document.hidden || !cam.videoWidth) return;
  if (now - lastCamT < 1000 / Math.max(CFG.fps, 1) - 4) return;  // never above the configured rate
  lastCamT = now;
  const w = cam.videoWidth, h = cam.videoHeight, n = nextN++;
  let img = null;
  if (bitmapOk) {
    try { img = await createImageBitmap(cam); } catch (e) { bitmapOk = false; }
  }
  if (!img) img = snapCanvas(w, h);
  frames.push({ n, t: now, img, w, h });
  while (frames.length > MAX_BUFFER) dropFrame(frames.shift());
  camN++;
  send(n, now, img, w, h);
}

function dropFrame(f) { if (f && f.img && f.img.close) f.img.close(); }

// --------------------------------------------------------------- PC link
const up = document.createElement('canvas');
const upx = up.getContext('2d');

function send(n, t, img, w, h) {
  if (inflight >= 2 || t - lastSent < 1000 / CFG.fps - 6) return;
  lastSent = t;
  const s = Math.min(1, CFG.upload_width / Math.max(w, h));
  const uw = Math.round(w * s), uh = Math.round(h * s);
  if (up.width !== uw || up.height !== uh) { up.width = uw; up.height = uh; }
  upx.drawImage(img, 0, 0, uw, uh);
  inflight++;
  sentN++;
  up.toBlob((b) => {
    if (!b) { inflight--; return; }
    fetch(`/frame?${Q}&s=${SESSION}&n=${n}&t=${(t / 1000).toFixed(4)}`,
      { method: 'POST', body: b, headers: { 'Content-Type': 'image/jpeg' } })
      .then((r) => {
        if (r.status === 403) throw new Error('key');
        return r.status === 200 ? r.json() : null;
      })
      .then((d) => { if (d) onResult(n, t, d); })
      .catch((e) => { if (e && e.message === 'key') toast("Chiave errata: usa l'indirizzo completo stampato sul PC.", 5000); })
      .finally(() => { inflight--; });
  }, 'image/jpeg', CFG.quality);
}

function onResult(n, t, d) {
  const now = performance.now();
  results.set(n, { d, at: now });
  lastResult = d;
  lastResultAt = now;
  gotN++;
  lat.push(now - t);
  if (lat.length > 40) lat.shift();
  const s = lat.slice().sort((a, b) => a - b);
  const p90 = s[Math.min(s.length - 1, Math.floor(s.length * 0.9))];
  const target = clamp(p90 + 40, 80, 400);
  delay += (target - delay) * 0.08;   // slow changes: no visible jumps
  for (const k of results.keys()) if (k < n - 120) results.delete(k);
  if (d.gal != null && d.gal !== galleryV) loadGallery(d.gal);
  if (d.cloud) cloudButton(d.cloud);
}

const CLOUD_PROBLEM = {
  'NO CHIAVE': 'CLOUD: manca la chiave API sul PC (file .anthropic_key, vedi README)',
  'CHIAVE ERRATA': 'CLOUD: la chiave API è stata rifiutata',
  OFFLINE: 'CLOUD: il PC non raggiunge internet, riprovo da solo',
  LIMITE: 'CLOUD: limite di spesa della sessione raggiunto',
  ERRORE: 'CLOUD: errore, resta il riconoscimento locale',
};
function cloudButton(c) {
  const b = $('cld');
  b.hidden = false;
  if (cloudWant !== null && (c.on === cloudWant || performance.now() - cloudWantAt > 4000)) cloudWant = null;
  const on = cloudWant !== null ? cloudWant : c.on;
  const bad = on && CLOUD_PROBLEM[c.st];
  b.textContent = on ? 'CLOUD ON' : 'CLOUD OFF';
  b.classList.toggle('on', on && !bad);
  b.classList.toggle('warn', !!bad);
  if (c.on && c.st !== cloudSt && CLOUD_PROBLEM[c.st]) toast(CLOUD_PROBLEM[c.st], 5000);
  cloudSt = c.on ? c.st : '';
}

// analysis for camera frame n: its own, or interpolated between neighbours
function resultFor(n) {
  const ex = results.get(n);
  if (ex) return { d: ex.d, exact: true };
  let a = null, b = null;
  for (const [k, v] of results) {
    if (k < n) { if (!a || k > a.n) a = { n: k, d: v.d }; }
    else if (!b || k < b.n) b = { n: k, d: v.d };
  }
  if (a && b && b.n - a.n <= 12) return { d: lerpResult(a, b, (n - a.n) / (b.n - a.n)), exact: false };
  if (a && n - a.n <= 10) return { d: a.d, stale: true };
  if (b && b.n - n <= 4) return { d: b.d, stale: true };
  return null;
}

function lerpResult(a, b, u) {
  const prev = new Map();
  for (const o of a.d.objs) if (o.id != null) prev.set(o.id, o);
  const objs = [];
  for (const o of b.d.objs) {
    const p = o.id != null ? prev.get(o.id) : null;
    if (p) {
      objs.push(Object.assign({}, o, { b: o.b.map((v, i) => p.b[i] + (v - p.b[i]) * u) }));
      prev.delete(o.id);
    } else if (u >= 0.5) objs.push(o);
  }
  if (u < 0.5) for (const o of prev.values()) objs.push(o);
  // blur: both neighbours' areas, so nothing slips through between them
  return Object.assign({}, b.d, { objs, blur: (a.d.blur || []).concat(b.d.blur || []) });
}

// ------------------------------------------------------------------- GPS
function startGps() {
  if (!navigator.geolocation) { gpsErr = 'NON DISPONIBILE'; return; }
  navigator.geolocation.watchPosition((p) => {
    const c = p.coords;
    gps = { acc: c.accuracy, speed: c.speed, heading: c.heading, at: performance.now() };
    gpsErr = null;
    if (performance.now() - lastGpsPost > 900) {
      lastGpsPost = performance.now();
      fetch('/gps?' + Q, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ lat: c.latitude, lon: c.longitude, acc: c.accuracy, speed: c.speed, heading: c.heading }) })
        .catch(() => {});
    }
  }, (e) => { gpsErr = e.code === 1 ? 'NEGATO' : 'NON DISPONIBILE'; },
  { enableHighAccuracy: true, maximumAge: 1000, timeout: 20000 });
}

async function keepAwake() {
  try { if (navigator.wakeLock && (!wake || wake.released)) wake = await navigator.wakeLock.request('screen'); } catch (e) { /* not supported */ }
}

// --------------------------------------------------------------- gallery
function loadGallery(v) {
  if (galleryBusy) return;
  galleryBusy = true;
  fetch('/gallery.json?' + Q).then((r) => r.json()).then((list) => {
    const old = new Set(gallery.map((g) => g.id));
    gallery = list;
    galleryV = v;
    const fresh = list.find((g) => !old.has(g.id));
    if (fresh && old.size) { galleryNewId = fresh.id; galleryNewAt = performance.now(); }
    if (!$('gallery').hidden) renderGalleryGrid();
  }).catch(() => {}).finally(() => { galleryBusy = false; });
}

function cropURL(g) { return `/crop/${g.id}.jpg?${Q}&v=${g.v}`; }

function cropImg(g) {
  const key = g.id + '_' + g.v;
  let im = imgCache.get(key);
  if (!im) {
    im = new Image();
    im.src = cropURL(g);
    imgCache.set(key, im);
    if (imgCache.size > 120) imgCache.delete(imgCache.keys().next().value);
  }
  return im.complete && im.naturalWidth ? im : null;
}

function galleryDesc(g) {
  return [g.color, g.body, g.status].filter(Boolean).join(' · ') || g.label;
}

function renderGalleryGrid() {
  const grid = $('grid');
  grid.innerHTML = '';
  $('gtitle').textContent = `ULTIME AUTO (${gallery.length})`;
  if (!gallery.length) {
    grid.innerHTML = '<div class="gcard"><div class="t">Nessun veicolo ancora</div><div class="d">compaiono qui quando passano vicino</div></div>';
    return;
  }
  for (const g of gallery) {
    const c = document.createElement('div');
    c.className = 'gcard';
    const im = document.createElement('img');
    im.loading = 'lazy';
    im.src = cropURL(g);
    const t = document.createElement('div');
    t.className = 't';
    t.textContent = (g.title || g.label) + (g.sub ? ' ' + g.sub : '');
    const d = document.createElement('div');
    d.className = 'd';
    d.textContent = `${g.clock} · ${galleryDesc(g)}`;
    c.append(im, t, d);
    c.onclick = () => {
      $('gimg').src = cropURL(g);
      $('ginfo').innerHTML = '';
      const rows = [g.title || g.label, g.sub, galleryDesc(g), g.special,
        g.conf != null ? `IDENTIFICAZIONE ${Math.round(g.conf * 100)}% ${g.src || ''}` : null,
        g.plate ? 'TARGA MASCHERATA' : null, 'VISTA ALLE ' + g.clock];
      for (const r of rows.filter(Boolean)) { const p = document.createElement('div'); p.textContent = r; $('ginfo').append(p); }
      $('gview').hidden = false;
    };
    grid.append(c);
  }
}

// --------------------------------------------------------------- drawing
const tmp = document.createElement('canvas');
const tctx = tmp.getContext('2d');

function soften(img, sx, sy, sw, sh, dx, dy, dw, dh, w, h) {
  // average down to a w x h grid, then smooth back up: a strong blur, cheap enough for every frame
  w = Math.max(2, Math.round(w)); h = Math.max(2, Math.round(h));
  if (tmp.width < w || tmp.height < h) { tmp.width = Math.max(tmp.width, w); tmp.height = Math.max(tmp.height, h); }
  tctx.imageSmoothingEnabled = true;
  tctx.imageSmoothingQuality = 'high';
  tctx.drawImage(img, sx, sy, sw, sh, 0, 0, w, h);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(tmp, 0, 0, w, h, dx, dy, dw, dh);
}

function drawBlur(f, V, list, stale) {
  for (const b0 of list) {
    let b = b0;
    if (stale) {  // older analysis: cover a bit more
      const ex = (b[2] - b[0]) * 0.2, ey = (b[3] - b[1]) * 0.2;
      b = [b[0] - ex, b[1] - ey, b[2] + ex, b[3] + ey];
    }
    const sx = clamp(b[0], 0, 1) * f.w, sy = clamp(b[1], 0, 1) * f.h;
    const sw = (clamp(b[2], 0, 1) - clamp(b[0], 0, 1)) * f.w, sh = (clamp(b[3], 0, 1) - clamp(b[1], 0, 1)) * f.h;
    if (sw < 2 || sh < 2) continue;
    const r = mapBox([sx / f.w, sy / f.h, (sx + sw) / f.w, (sy + sh) / f.h], V);
    // about 3 cells across the short side: a plate or a face keeps only its average colours
    const cell = Math.min(sw, sh) / 3;
    soften(f.img, sx, sy, sw, sh, r[0], r[1], r[2] - r[0], r[3] - r[1], sw / cell, sh / cell);
  }
}

function drawFrame(f, R, now, dt) {
  const W = stage.width, H = stage.height;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = 1;
  ctx.fillStyle = '#04070a';
  ctx.fillRect(0, 0, W, H);
  const V = videoRect(f);
  const d = R ? R.d : null;
  const pcAlive = now - lastResultAt < 1500;

  ctx.save();
  ctx.beginPath();
  ctx.rect(V.dx, V.dy, V.dw, V.dh);
  ctx.clip();
  try {
    if (d) {
      ctx.drawImage(f.img, V.sx, V.sy, V.sw, V.sh, V.dx, V.dy, V.dw, V.dh);
      drawBlur(f, V, d.blur || [], R.stale);
    } else {
      // no analysis for this picture: nothing may be shown unblurred
      soften(f.img, V.sx, V.sy, V.sw, V.sh, V.dx, V.dy, V.dw, V.dh, V.dw / 40, V.dh / 40);
      ctx.fillStyle = 'rgba(0,0,0,0.45)';
      ctx.fillRect(V.dx, V.dy, V.dw, V.dh);
      text(pcAlive ? 'SINCRONIZZAZIONE…' : 'IN ATTESA DEL PC…', V.dx + V.dw / 2, V.dy + V.dh / 2, 30, TXT, 700, 'center');
      if (!pcAlive) text('controlla che aiview.py live --source phone sia acceso', V.dx + V.dw / 2, V.dy + V.dh / 2 + 40, 18, DIM, 500, 'center');
    }
  } catch (e) { /* frame closed under us: skip this paint */ }
  if (hudOn && d) {
    drawScan(V, now);
    drawReticle(V);
    drawObjects(d, V, now, dt);
  }
  ctx.restore();

  if (hudOn) {
    if (layout === 'v') {
      drawHeaderV(d, f, now);
      drawBottomV(d, now);
    } else {
      drawHeaderH(d, f, now);
      drawBottomH(d, now);
    }
    drawFooter(d, now);
  } else if (recorder) {
    drawRecDot(W - 40, 44, now);
  }
}

function drawScan(V, now) {
  const y = V.dy + ((now / 4200) % 1) * V.dh;
  const g = ctx.createLinearGradient(0, y - 60, 0, y);
  g.addColorStop(0, 'rgba(67,214,255,0)');
  g.addColorStop(1, 'rgba(67,214,255,0.07)');
  ctx.fillStyle = g;
  ctx.fillRect(V.dx, y - 60, V.dw, 60);
  ctx.fillStyle = 'rgba(67,214,255,0.18)';
  ctx.fillRect(V.dx, y, V.dw, 1);
}

function drawReticle(V) {
  const cx = V.dx + V.dw / 2, cy = V.dy + V.dh / 2, r = 16;
  ctx.strokeStyle = 'rgba(67,214,255,0.55)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.moveTo(cx - r - 12, cy); ctx.lineTo(cx - r - 3, cy);
  ctx.moveTo(cx + r + 3, cy); ctx.lineTo(cx + r + 12, cy);
  ctx.moveTo(cx, cy - r - 12); ctx.lineTo(cx, cy - r - 3);
  ctx.moveTo(cx, cy + r + 3); ctx.lineTo(cx, cy + r + 12);
  ctx.stroke();
  ctx.fillStyle = RED;
  ctx.fillRect(cx - 2, cy - 2, 4, 4);
}

function objKey(o, i) { return o.id != null ? o.id : `x${o.c}_${i}`; }

function drawObjects(d, V, now, dt) {
  const seen = new Set();
  const items = [];
  const k = 1 - Math.exp(-dt / 45);
  d.objs.forEach((o, i) => {
    const key = objKey(o, i);
    const target = mapBox(o.b, V);
    let s = tracks.get(key);
    if (!s) { s = { born: now, box: target.slice(), card: null, title: null, typedAt: now }; tracks.set(key, s); }
    for (let j = 0; j < 4; j++) s.box[j] += (target[j] - s.box[j]) * k;
    s.last = now;
    s.o = o;
    seen.add(key);
    items.push(s);
  });
  for (const [key, s] of tracks) {
    if (seen.has(key)) continue;
    const gone = now - s.last;
    if (gone > 350) { tracks.delete(key); continue; }
    drawBox(s, now, 1 - gone / 350);
  }
  for (const s of items) drawBox(s, now, 1);

  const maxCards = layout === 'v' ? 2 : 3;
  const withCards = items.filter((s) => s.o.card && area(s.box) > 2500)
    .sort((a, b) => area(b.box) - area(a.box)).slice(0, maxCards);
  const cardSet = new Set(withCards);
  for (const s of items) if (!cardSet.has(s)) s.card = null;
  placeCards(withCards, V, now, dt);
}

function drawBox(s, now, alpha) {
  const o = s.o;
  const color = COL[o.g] || COL.object;
  const e = ease((now - s.born) / 280);
  let [x1, y1, x2, y2] = s.box;
  const w = x2 - x1, h = y2 - y1;
  const inf = (1 - e) * 0.35;  // "lock-on": brackets close in on the object
  x1 -= w * inf; x2 += w * inf; y1 -= h * inf; y2 += h * inf;
  ctx.globalAlpha = alpha * (0.25 + 0.75 * e);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.globalAlpha *= 0.45;
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  ctx.globalAlpha = alpha * (0.25 + 0.75 * e);
  const L = clamp(Math.min(x2 - x1, y2 - y1) * 0.22, 8, 42);
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(x1, y1 + L); ctx.lineTo(x1, y1); ctx.lineTo(x1 + L, y1);
  ctx.moveTo(x2 - L, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + L);
  ctx.moveTo(x2, y2 - L); ctx.lineTo(x2, y2); ctx.lineTo(x2 - L, y2);
  ctx.moveTo(x1 + L, y2); ctx.lineTo(x1, y2); ctx.lineTo(x1, y2 - L);
  ctx.stroke();
  ctx.fillStyle = RED;
  ctx.fillRect((x1 + x2) / 2 - 3, (y1 + y2) / 2 - 3, 6, 6);

  if (!s.card) {  // compact label (vehicles with a card show it there instead)
    let label = `${o.l}${o.id != null ? ' #' + pad(o.id) : ''} ${Math.round(o.p * 100)}%`;
    let lc = color;
    if (o.card && o.card.src) label = `${o.card.title} #${pad(o.id)}`;
    if (o.light) { label = `${o.l} // ${o.light}`; lc = LIGHT_COL[o.light] || color; }
    const size = 21, wpx = tw(label, size, 600) + 16;
    const lx = clamp(x1, 2, stage.width - wpx - 2), ly = Math.max(y1 - 6, 30);
    ctx.fillStyle = 'rgba(4,7,10,0.74)';
    ctx.fillRect(lx, ly - 26, wpx, 30);
    ctx.fillStyle = lc;
    ctx.fillRect(lx, ly - 26, 4, 30);
    text(label, lx + 10, ly - 4, size, TXT, 600);
  }
  ctx.globalAlpha = 1;
}

function cardRows(s, now) {
  const o = s.o, c = o.card;
  if (s.title !== c.title) { s.title = c.title; s.typedAt = now; }
  const n = Math.floor((now - s.typedAt) / 30);
  const typing = n < c.title.length;
  const head = `VEH ${pad(o.id)} // ${c.title.slice(0, n)}`;
  const rows = [];
  if (c.sub) rows.push(['GEN', c.sub]);
  rows.push(['COLORE', c.color || '—']);
  rows.push(['TIPO', c.body || '—']);
  if (c.special) rows.push(['SPEC', c.special, RED]);
  if (c.status) {
    rows.push(['STATO', c.status + (c.kmh ? ` ~${c.kmh} KM/H` : ''), c.status === 'IN MOVIMENTO' ? WARN : GOOD]);
  } else rows.push(['STATO', 'ANALISI…', DIM]);
  if (c.dist != null) rows.push(['DIST', `${c.dist} M`]);
  rows.push(['ID', c.conf != null ? `${Math.round(c.conf * 100)}% ${c.src || ''}` : (c.resolving ? 'RISOLUZIONE…' : 'IN ATTESA'),
    c.conf != null ? TXT : DIM, c.conf]);
  if (c.plate) rows.push(['TARGA', '■■■■■■■ MASCHERATA', DIM]);
  return { head, rows, cursor: typing || (c.resolving && !c.src) };
}

function placeCards(items, V, now, dt) {
  const placed = [];
  const cw = layout === 'v' ? 420 : 440;
  const k = 1 - Math.exp(-dt / 110);
  items.sort((a, b) => a.box[1] - b.box[1]);
  for (const s of items) {
    const info = cardRows(s, now);
    const ch = CARD_HEAD + info.rows.length * CARD_ROW + 14;
    const b = s.box;
    let x = b[2] + 22;
    let side = 1;
    if (x + cw > V.dx + V.dw - 10) { x = b[0] - 22 - cw; side = -1; }
    x = clamp(x, V.dx + 10, V.dx + V.dw - cw - 10);
    let y = clamp(b[1] - 10, V.dy + 10, V.dy + V.dh - ch - 10);
    for (const p of placed) {
      if (x < p.x + p.w && x + cw > p.x && y < p.y + p.h + 8 && y + ch > p.y - 8) y = p.y + p.h + 12;
    }
    if (!s.card) s.card = { x, y, born: now };
    s.card.x += (x - s.card.x) * k;
    s.card.y += (y - s.card.y) * k;
    placed.push({ x: s.card.x, y: s.card.y, w: cw, h: ch });
    drawCard(s, info, s.card.x, s.card.y, cw, ch, side, now);
  }
}

function drawCard(s, info, x, y, w, h, side, now) {
  const e = ease((now - s.card.born) / 300);
  const color = COL[s.o.g] || COL.vehicle;
  ctx.globalAlpha = e;
  x += (1 - e) * 24 * side;
  // leader line from the box corner to the card
  const b = s.box;
  const bx = side > 0 ? b[2] : b[0], by = b[1] + 4;
  const cx = side > 0 ? x : x + w, cy = y + CARD_HEAD / 2;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(bx, by); ctx.lineTo(bx + (cx - bx) * 0.5, cy); ctx.lineTo(cx, cy);
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.fillRect(bx - 3, by - 3, 6, 6);

  ctx.fillStyle = PANEL;
  ctx.fillRect(x, y, w, h);
  ctx.fillStyle = 'rgba(67,214,255,0.14)';
  ctx.fillRect(x, y, w, CARD_HEAD);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.strokeRect(x + 1, y + 1, w - 2, h - 2);
  ctx.fillStyle = RED;
  ctx.fillRect(x, y, 5, CARD_HEAD);
  let head = info.head;
  if (info.cursor && Math.floor(now / 350) % 2 === 0) head += '▌';
  text(head, x + 16, y + 31, 23, TXT, 700);
  let ry = y + CARD_HEAD + 31;
  for (const r of info.rows) {
    text(r[0], x + 16, ry, 19, DIM, 600);
    if (r[0] === 'ID' && r[3] != null) {
      bar(x + 116, ry - 15, 120, 15, r[3], r[3] >= 0.5 ? GOOD : WARN);
      text(r[1], x + 248, ry, 20, r[2] || TXT, 600);
    } else {
      text(r[1], x + 116, ry, 20, r[2] || TXT, 600);
    }
    ry += CARD_ROW;
  }
  ctx.globalAlpha = 1;
}

function drawRecDot(x, y, now) {
  if (Math.floor(now / 500) % 2 === 0) {
    ctx.fillStyle = RED;
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, Math.PI * 2);
    ctx.fill();
  }
}

function clockStr() {
  const d = new Date(), p = (x) => String(x).padStart(2, '0');
  return [`${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`, `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`];
}

function fit(s, size, weight, maxW) {  // cut a line to a width, with an ellipsis
  s = String(s);
  if (tw(s, size, weight) <= maxW) return s;
  while (s.length > 1 && tw(s + '…', size, weight) > maxW) s = s.slice(0, -1);
  return s + '…';
}

function infoLines(d, f) {
  const lines = [];
  lines.push(['CAM', `${camLabel()} // ${f ? f.w + 'X' + f.h : '—'} // ${Math.round(camFps)} FPS`]);
  let link = 'PC NON COLLEGATO';
  if (d) {
    link = `PC ${d.fps != null ? Math.round(d.fps) : '—'} FPS // RITARDO ${Math.round(delay)} MS // `;
    const c = d.cloud;  // Claude refinement: state, requests, estimated spend
    link += !c ? `↑${Math.round(rateUp)} ↓${Math.round(rateDn)}`
      : !c.on ? 'CLOUD OFF (LOCALE)'
      : `CLOUD ${c.st === 'ATTIVO' ? c.n + ' · $' + c.usd.toFixed(2) : c.st}`;
  }
  lines.push(['LINK', link]);
  const env = d && d.env;
  if (env && env.temp != null) {
    lines.push(['ENV', `${Math.round(env.temp)}°C // ${env.sky}${env.rain != null ? ` // PIOGGIA ${env.rain}%` : ''}`]);
  } else lines.push(['ENV', gpsErr ? 'METEO NON DISPONIBILE (SERVE IL GPS)' : 'METEO IN ARRIVO…']);
  const ego = d && d.ego;
  let g = gpsErr ? gpsErr : (gps ? `±${Math.round(gps.acc)} M` : 'IN ATTESA');
  if (ego && ego.hdg) g += ` // ${ego.hdg}`;
  if (ego && ego.kmh != null) g += ` // ${Math.round(ego.kmh)} KM/H${ego.src === 'VIDEO' ? ' (VIDEO)' : ''}`;
  lines.push(['GPS', g]);
  return lines;
}

function counterRows(d) {
  const c = (d && d.cnt) || {};
  return [['VEICOLI', animNum('veh', c.veh)], ['IN MOV.', animNum('mov', c.mov)],
    ['TARGHE', animNum('plates', c.plates)], ['FERMI', animNum('stop', c.stop)],
    ['IDENTIF.', animNum('id', c.id)], ['PERSONE', animNum('ppl', c.ppl)],
    ['ANIMALI', animNum('ani', c.ani)], ['OGGETTI', animNum('obj', c.obj)]];
}

function recLabel(now) {
  if (!recorder) return ['LIVE', TXT];
  const s = Math.floor((now - recStart) / 1000);
  return [`REC ${pad(Math.floor(s / 60), 2)}:${pad(s % 60, 2)}`, RED];
}

function drawCounters(d, x0, y0, colW, rowH, labelSize, valueSize) {
  counterRows(d).forEach(([k, v], i) => {
    const cx = x0 + (i % 2) * colW, cy = y0 + Math.floor(i / 2) * rowH;
    text(k, cx, cy, labelSize, DIM, 700);
    text(v == null ? '—' : pad(v), cx + colW - 14, cy, valueSize, i === 1 ? WARN : TXT, 700, 'right');
  });
}

function drawHeaderV(d, f, now) {
  const W = stage.width;
  ctx.fillStyle = '#05080c';
  ctx.fillRect(0, 0, W, VIDEO_TOP_V);
  const [date, time] = clockStr();
  text(CFG.title, 28, 54, 38, TXT, 700);
  const [rl, rc] = recLabel(now);
  text(rl, W - 28, 52, 30, rc, 700, 'right');
  if (recorder) drawRecDot(W - 46 - tw(rl, 30, 700), 42, now);
  text(`${date}  ${time}`, 28, 88, 23, DIM, 600);
  ctx.fillStyle = RED;
  ctx.fillRect(28, 102, 72, 4);
  ctx.fillStyle = EDGE;
  ctx.fillRect(106, 103, W - 134, 1);
  const x0 = W - 376;  // counters column
  let y = 142;
  for (const [k, v] of infoLines(d, f)) {
    text(k, 28, y, 19, DIM, 700);
    text(fit(v, 20, 500, x0 - 100 - 24), 100, y, 20, TXT, 500);
    y += 32;
  }
  drawCounters(d, x0, 142, 180, 32, 18, 21);
  ctx.fillStyle = RED;
  ctx.fillRect(0, VIDEO_TOP_V - 3, W, 3);
}

function drawHeaderH(d, f, now) {
  const W = stage.width;
  const [date, time] = clockStr();
  panel(24, 24, 760, 236, null);
  text(CFG.title, 46, 68, 36, TXT, 700);
  text(`${date}  ${time}`, 46, 102, 21, DIM, 600);
  ctx.fillStyle = RED;
  ctx.fillRect(46, 114, 66, 4);
  let y = 150;
  for (const [k, v] of infoLines(d, f)) {
    text(k, 46, y, 18, DIM, 700);
    text(fit(v, 19, 500, 640), 116, y, 19, TXT, 500);
    y += 30;
  }
  const pw = 420;
  panel(W - pw - 24, 24, pw, 236, null);
  const [rl, rc] = recLabel(now);
  text(rl, W - 46, 66, 28, rc, 700, 'right');
  if (recorder) drawRecDot(W - 62 - tw(rl, 28, 700), 56, now);
  drawCounters(d, W - pw - 2, 112, 196, 36, 18, 22);
}

function hostRows(d) {
  const h = d && d.host;
  if (!h) return { rows: [], best: null, state: 'CLIP IN AVVIO…', conf: 0 };
  return { rows: h.lines || [], best: h.best, state: h.state, conf: h.conf || 0, scene: h.scene };
}

function drawHost(x, y, w, h, d) {
  panel(x, y, w, h, 'VEICOLO HOST');
  const H = hostRows(d);
  const by = y + h - 62;  // "best guess" block at the bottom
  let ry = y + 76;
  if (H.scene) {
    text('SCENA', x + 18, ry, 18, DIM, 700);
    text(SCENE_IT[H.scene] || String(H.scene).toUpperCase(), x + w - 18, ry, 20, TXT, 700, 'right');
    ry += 34;
  }
  if (!H.rows.length && ry + 28 < by - 30) {
    text('INQUADRA VOLANTE E CRUSCOTTO', x + 18, ry, 18, DIM, 600);
    text('PER RICONOSCERE LA TUA AUTO', x + 18, ry + 28, 18, DIM, 600);
  }
  for (const r of H.rows) {
    if (ry > by - 36) break;
    text('✓ ' + r[0], x + 18, ry, 18, DIM, 600);
    text(fit(r[1], 20, 700, w * 0.45), x + w - 18, ry, 20, TXT, 700, 'right');
    ry += 34;
  }
  text('MIGLIOR STIMA', x + 18, by, 17, DIM, 700);
  bar(x + w - 170, by - 14, 152, 14, H.conf, H.conf >= 0.6 ? GOOD : WARN);
  text(fit(H.best ? `${H.best} // ${H.state}` : H.state, 21, 700, w - 36), x + 18, by + 32, 21,
    H.state === 'CONFERMATA' ? GOOD : H.state === 'PROBABILE' ? WARN : DIM, 700);
}

let recentRect = null;  // where the "recent cars" panel is: tapping it opens the gallery
function drawRecent(x, y, w, h, cols, rows, now) {
  recentRect = [x, y, w, h];
  panel(x, y, w, h, 'ULTIME AUTO', COL.vehicle);
  text(`${gallery.length}/50  ·  GALLERIA ▸`, x + w - 18, y + 31, 17, DIM, 600, 'right');
  const gap = 12, top = y + 56, cellW = (w - 36 - gap * (cols - 1)) / cols;
  const cellH = (h - 70 - gap * (rows - 1)) / rows;
  const imgH = cellH - 58;
  for (let i = 0; i < cols * rows; i++) {
    const cx = x + 18 + (i % cols) * (cellW + gap), cy = top + Math.floor(i / cols) * (cellH + gap);
    const g = gallery[i];
    ctx.strokeStyle = EDGE;
    ctx.lineWidth = 1;
    ctx.strokeRect(cx + 0.5, cy + 0.5, cellW - 1, cellH - 1);
    if (!g) {
      text('IN ATTESA', cx + cellW / 2, cy + imgH / 2 + 6, 16, FAINT, 600, 'center');
      continue;
    }
    const im = cropImg(g);
    if (im) {  // cover-fit the crop in its cell
      const k = Math.max(cellW / im.naturalWidth, imgH / im.naturalHeight);
      const sw = cellW / k, sh = imgH / k;
      ctx.drawImage(im, (im.naturalWidth - sw) / 2, (im.naturalHeight - sh) / 2, sw, sh, cx, cy, cellW, imgH);
    }
    if (g.id === galleryNewId && now - galleryNewAt < 1200) {
      ctx.strokeStyle = COL.vehicle;
      ctx.lineWidth = 4;
      ctx.globalAlpha = 1 - (now - galleryNewAt) / 1200;
      ctx.strokeRect(cx + 2, cy + 2, cellW - 4, cellH - 4);
      ctx.globalAlpha = 1;
    }
    text(fit(g.title || g.label, 19, 700, cellW - 14), cx + 8, cy + imgH + 25, 19, TXT, 700);
    text(fit(`${g.clock} · ${galleryDesc(g)}`, 15, 600, cellW - 14), cx + 8, cy + imgH + 48, 15, DIM, 600);
  }
}

function drawBottomV(d, now) {
  const W = stage.width;
  const y = VIDEO_TOP_V + W + 14, h = stage.height - y - 70;
  drawHost(20, y, 440, h, d);
  drawRecent(474, y, W - 494, h, 2, 2, now);
}

function drawBottomH(d, now) {
  const H = stage.height;
  drawHost(24, H - 300, 540, 246, d);
  drawRecent(stage.width - 24 - 880, H - 300, 880, 246, 4, 1, now);
}

function drawFooter(d, now) {
  const W = stage.width, H = stage.height;
  const y = H - 19;
  if (layout === 'v') {
    ctx.fillStyle = '#05080c';
    ctx.fillRect(0, H - 56, W, 56);
    ctx.fillStyle = RED;
    ctx.fillRect(0, H - 56, W, 3);
  }
  const vis = d ? d.objs : [];
  const veh = vis.filter((o) => o.g === 'vehicle').length;
  const mov = vis.filter((o) => o.card && o.card.status === 'IN MOVIMENTO').length;
  const plates = vis.filter((o) => o.card && o.card.plate).length;
  const left = `DETECT // VEH ${veh}  MOV ${mov}  TARGHE ${plates}  OGG ${vis.length}`;
  const priv = d ? d.priv : '—';
  text(left, 24, y, 20, TXT, 600);
  text(`PRIV ${priv}`, W / 2 + (layout === 'v' ? 180 : 280), y, 20, priv === 'ON' ? GOOD : RED, 700, 'center');
  text(clockStr()[1], W - 24, y, 20, DIM, 600, 'right');
}

function drawWaiting(now) {
  const W = stage.width, H = stage.height;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#04070a';
  ctx.fillRect(0, 0, W, H);
  text(CFG.title, W / 2, H / 2 - 20, 40, COL.vehicle, 700, 'center');
  text(started ? 'AVVIO FOTOCAMERA…' : 'TOCCA PER INIZIARE', W / 2, H / 2 + 30, 22, DIM, 600, 'center');
}

// ------------------------------------------------------------ main loop
function render(now) {
  requestAnimationFrame(render);
  const dt = clamp(now - (prevNow || now), 0, 100);
  prevNow = now;
  applyLayout();
  if (now - lastRateAt >= 1000) {
    const s = (now - lastRateAt) / 1000 || 1;
    rateUp = sentN / s; rateDn = gotN / s; camFps = camN / s;
    sentN = 0; gotN = 0; camN = 0; lastRateAt = now;
  }
  if (!frames.length) { drawWaiting(now); return; }
  const target = now - delay;
  let f = frames[0];
  for (const x of frames) { if (x.t <= target) f = x; else break; }
  while (frames.length > 2 && frames[0] !== f && frames[1].t <= f.t) dropFrame(frames.shift());
  drawFrame(f, resultFor(f.n), now, dt);
}

// --------------------------------------------------------------- controls
let barTimer = null;
function showBar() {
  $('bar').classList.remove('hide');
  clearTimeout(barTimer);
  barTimer = setTimeout(() => { if ($('gallery').hidden) $('bar').classList.add('hide'); }, 5000);
}
stage.addEventListener('click', (e) => {
  const r = stage.getBoundingClientRect();
  const x = (e.clientX - r.left) * stage.width / r.width, y = (e.clientY - r.top) * stage.height / r.height;
  const q = recentRect;
  if (hudOn && q && x >= q[0] && x <= q[0] + q[2] && y >= q[1] && y <= q[1] + q[3]) $('gal').onclick();
  else showBar();
});

function recMimeType() {
  if (!window.MediaRecorder || !stage.captureStream) return null;
  return ['video/mp4;codecs=avc1.640028', 'video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm']
    .find((m) => MediaRecorder.isTypeSupported(m)) || null;
}

function startRec() {
  if (lastResult && lastResult.save_ok === false) {
    toast('Sul PC la sfocatura delle targhe non è attiva: non registro.', 4000);
    return;
  }
  const mime = recMimeType();
  if (!mime) { toast('Questo browser non può registrare il video.', 4000); return; }
  try {
    recorder = new MediaRecorder(stage.captureStream(30), { mimeType: mime, videoBitsPerSecond: CFG.rec_mbps * 1e6 });
  } catch (e) { toast('Registrazione non disponibile: ' + e.name, 4000); recorder = null; return; }
  recChunks = [];
  recMime = mime;
  recorder.ondataavailable = (e) => { if (e.data && e.data.size) recChunks.push(e.data); };
  recorder.onstop = () => {
    recBlob = new Blob(recChunks, { type: mime.split(';')[0] });
    recChunks = [];
    const mb = (recBlob.size / 1e6).toFixed(1);
    $('savemsg').textContent = `Video pronto (${mb} MB)`;
    $('save').hidden = false;
  };
  recorder.start(1000);
  recStart = performance.now();
  layoutLocked = true;
  $('rec').classList.add('on');
  $('rec').textContent = '■ STOP';
  $('save').hidden = true;
}

function stopRec() {
  if (!recorder) return;
  try { recorder.stop(); } catch (e) { /* already stopped */ }
  recorder = null;
  layoutLocked = false;
  $('rec').classList.remove('on');
  $('rec').innerHTML = '&#9679; REC';
}

async function shareOrDownload(blob, name) {
  const file = new File([blob], name, { type: blob.type });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try { await navigator.share({ files: [file] }); return true; } catch (e) { if (e.name === 'AbortError') return false; }
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(file);
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  return true;
}

$('rec').onclick = () => { keepAwake(); showBar(); if (recorder) stopRec(); else startRec(); };
$('savebtn').onclick = async () => {
  if (!recBlob) return;
  const ext = recMime.includes('mp4') ? 'mp4' : 'webm';
  if (await shareOrDownload(recBlob, `aiview_${stamp()}.${ext}`)) $('save').hidden = true;
};
$('savex').onclick = () => { $('save').hidden = true; recBlob = null; };
$('shot').onclick = () => {
  showBar();
  stage.toBlob((b) => { if (b) shareOrDownload(b, `aiview_${stamp()}.jpg`); }, 'image/jpeg', 0.92);
};
$('lay').onclick = () => {
  showBar();
  if (layoutLocked) { toast('Il layout non cambia durante la registrazione'); return; }
  layoutPref = { auto: 'v', v: 'h', h: 'auto' }[layoutPref] || 'auto';
  localStorage.setItem('aiview-layout', layoutPref);
  toast({ auto: 'LAYOUT AUTOMATICO (segue la rotazione)', v: 'LAYOUT VERTICALE 9:16', h: 'LAYOUT ORIZZONTALE 16:9' }[layoutPref]);
};
$('hud').onclick = () => { showBar(); hudOn = !hudOn; toast(hudOn ? 'HUD ACCESO' : 'HUD SPENTO (solo video sfocato)'); };
$('sw').onclick = async () => {
  showBar();
  if (devices.length < 2) { toast('Una sola fotocamera disponibile'); return; }
  const cur = stream && stream.getVideoTracks()[0].getSettings().deviceId;
  const d = devices[(devices.findIndex((x) => x.deviceId === cur) + 1) % devices.length];
  localStorage.setItem('aiview-cam', d.deviceId);
  try { await openCamera(); toast(d.label || 'Fotocamera cambiata'); } catch (e) { toast(camError(e), 4000); }
};
$('cld').onclick = () => {
  showBar();
  const c = lastResult && lastResult.cloud;
  if (!c) { toast('PC non collegato'); return; }
  const on = !(cloudWant !== null ? cloudWant : c.on);
  cloudWant = on; cloudWantAt = performance.now(); cloudSt = '';
  cloudButton(c);
  fetch('/cmd?' + Q + '&c=' + (on ? 'cloud_on' : 'cloud_off'), { method: 'POST' })
    .then((r) => { if (!r.ok) throw new Error(r.status); })
    .catch(() => { cloudWant = null; toast('Comando non arrivato al PC', 3000); });
  toast(on ? 'CLOUD ACCESO: Claude affina marca e modello (ritagli già sfocati)'
    : 'CLOUD SPENTO: solo riconoscimento locale sul PC', 3500);
};
$('gal').onclick = () => {
  $('gallery').hidden = false;
  $('gview').hidden = true;
  renderGalleryGrid();
  loadGallery(-2);
};
$('gclose').onclick = () => { $('gallery').hidden = true; showBar(); };
$('gview').onclick = (e) => { if (e.target.id !== 'gimg') $('gview').hidden = true; };

$('go').onclick = async () => {
  $('err').textContent = '';
  started = true;
  try {
    await openCamera();
  } catch (e) {
    started = false;
    $('err').textContent = camError(e);
    return;
  }
  $('start').hidden = true;
  keepAwake();
  startGps();
  captureLoop();
  showBar();
};

document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    if (recorder) stopRec();  // iOS stops the camera in background: close the video cleanly
    return;
  }
  if (!started) return;
  const tr = stream && stream.getVideoTracks()[0];
  if (!tr || tr.readyState === 'ended') openCamera().catch((e) => toast(camError(e), 4000));
  else cam.play().catch(() => {});
  keepAwake();
});

applyLayout();
requestAnimationFrame(render);
