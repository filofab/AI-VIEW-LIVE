// AI VIEW // BENCHMARK: can the iPhone run the analysis by itself, without the PC?
// Same models as the PC (ONNX), in full (fp32) and half precision (fp16), run by onnxruntime-web on the
// GPU (WebGPU) or the CPU (WebAssembly).
//
// iOS reloads a page it had to kill (too much memory, or suspended while the screen was locked). So every
// result is kept in localStorage and sent to the PC as soon as it exists; after a reload the test that was
// running is recorded as such and the series carries on with the others.
import * as ort from '/ort/ort.webgpu.min.mjs';

const K = new URLSearchParams(location.search).get('k') || '';
const Q = 'k=' + encodeURIComponent(K);
const $ = (id) => document.getElementById(id);
const WARM = 3, RUNS = 20, MAX_RUN_MS = 15000;
const STORE = 'aiview-bench-v3', STILL = 'aiview-bench-still', CACHE = 'aiview-bench-v1';
const OLD_STORES = ['aiview-bench-v2'];  // earlier versions of the page: their results are already on the PC
const COCO = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
  'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear',
  'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
  'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
  'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
  'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
  'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
  'teddy bear', 'hair drier', 'toothbrush'];
const VEHICLES = new Set([1, 2, 3, 5, 7]);  // bicycle, car, motorcycle, bus, truck

ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
ort.env.logLevel = 'error';

let manifest = [];
let st = null;            // everything that must survive a reload: see newState()
let sessionsMade = 0;     // model sessions created since this page was loaded
let busy = false, running = '', stopLive = false, stopQueue = false, wentHidden = false;
let stream = null, wake = null;

const status = (t, cls = '') => { const s = $('status'); s.textContent = t; s.className = cls; };
const med = (a) => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : NaN; };
const p90 = (a) => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(s.length * 0.9))] : NaN; };
const ms = (v) => (Number.isFinite(v) ? v.toFixed(v < 10 ? 1 : 0) : '—');
const mb = (b) => (b / 1e6).toFixed(0) + ' MB';
const EPS = ['webgpu', 'webnn', 'wasm'];
const epName = (ep) => ({ webgpu: 'GPU', webnn: 'NPU', wasm: 'CPU' }[ep] || ep);
const epSpec = (ep) => (ep === 'webnn' ? { name: 'webnn', deviceType: 'npu' } : ep);  // npu = the Neural Engine, if the browser lets us
const label = (id) => (manifest.find((m) => m.id === id) || { label: id }).label;
const errText = (e) => String((e && e.message) || e).slice(0, 160);
const sleep = (t) => new Promise((r) => setTimeout(r, t));
const sleepFrame = () => new Promise((r) => requestAnimationFrame(() => r()));
const yieldNow = (() => {  // lets the page repaint without waiting for the next screen refresh
  const ch = new MessageChannel(), q = [];
  ch.port1.onmessage = () => q.shift()();
  return () => new Promise((r) => { q.push(r); ch.port2.postMessage(0); });
})();

// ------------------------------------------------------------- saved state
function newState() {
  return { sid: Math.random().toString(36).slice(2, 10), at: new Date().toISOString(), device: null, still: null,
    micro: [], live: [], queue: [], queueAt: 0, pending: null };
}

function restore() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE) || 'null');
    if (s && s.sid && Array.isArray(s.micro) && Array.isArray(s.live) && Array.isArray(s.queue)) return s;
  } catch (e) { /* unreadable: start again */ }
  return null;
}

function save() {
  try { localStorage.setItem(STORE, JSON.stringify(st)); } catch (e) { /* storage full: results still go to the PC */ }
}

function reportBody() {
  return { sid: st.sid, at: st.at, device: st.device, still: st.still, micro: st.micro, live: st.live,
    models: manifest.map((m) => ({ id: m.id, bytes: m.bytes })) };
}

async function send(quiet = false) {
  if (!quiet) status('Invio…');
  try {
    const r = await fetch('/bench/result?' + Q, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(reportBody()) });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    if (!quiet) status('Risultati salvati sul PC (cartella bench_results).', 'good');
    return true;
  } catch (e) {
    if (!quiet) status('Invio non riuscito: ' + errText(e), 'bad');
    return false;
  }
}

// reloaded or closed by hand (when iOS kills the page nothing fires)
window.addEventListener('pagehide', () => { if (st && st.pending) { st.pending.left = true; save(); } });

// the camera and the timers stop in the background: numbers taken there would be wrong
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) return;
  wentHidden = true;
  stopLive = true;
  if (st && st.pending) { st.pending.hidden = true; save(); }
});

async function keepAwake() {
  try {
    if (navigator.wakeLock && (!wake || wake.released)) wake = await navigator.wakeLock.request('screen');
  } catch (e) { wake = null; }
  const on = !!(wake && !wake.released);
  const el = $('awake');
  if (el) {
    el.textContent = on ? 'Schermo: resta acceso durante le prove.'
      : 'Schermo: questo browser non può tenerlo acceso. Durante le prove metti Impostazioni › Schermo e luminosità › Blocco automatico › Mai.';
    el.className = on ? 'dim' : 'warn';
  }
}

// ------------------------------------------------------------------ device
function browserOf(ua) {
  const m = ua.match(/(CriOS|FxiOS|EdgiOS)\/(\d+)/);
  if (m) return `${{ CriOS: 'Chrome', FxiOS: 'Firefox', EdgiOS: 'Edge' }[m[1]]} ${m[2]}`;
  const v = ua.match(/Version\/([\d.]+).*Safari/);
  return v ? `Safari ${v[1]}` : '';
}

const usable = (ep) => ep === 'wasm' || !!(st && st.device && st.device[ep]);

async function deviceInfo() {
  const ua = navigator.userAgent;
  const d = { ua, browser: browserOf(ua), ios: ((ua.match(/OS ([\d_]+) like/) || [])[1] || '').replace(/_/g, '.'),
    cores: navigator.hardwareConcurrency || null, isolated: !!self.crossOriginIsolated, threads: ort.env.wasm.numThreads,
    webgpu: false, webnn: 'ml' in navigator, screen: `${screen.width}x${screen.height}@${devicePixelRatio}` };
  if (navigator.gpu) {
    try {
      const a = await navigator.gpu.requestAdapter();
      if (a) {
        const i = a.info || {};
        d.webgpu = true;
        d.gpu = { vendor: i.vendor || '', architecture: i.architecture || '', description: i.description || '' };
        d.f16 = a.features.has('shader-f16');
        d.maxBufferMB = Math.round(a.limits.maxBufferSize / 1e6);
      }
    } catch (e) { d.gpuErr = String(e); }
  }
  return d;
}

function showDevice(d) {
  const other = /^(Chrome|Firefox|Edge)/.test(d.browser) ? ' (su iPhone usa lo stesso motore di Safari)' : '';
  const lines = [
    `Browser: ${d.browser || '?'}${other}   iOS: ${d.ios || '?'}`,
    `WebGPU: ${d.webgpu ? 'SÌ' : 'NO'}${d.gpu ? ` (${[d.gpu.vendor, d.gpu.architecture].filter(Boolean).join(' ') || 'GPU'}${d.f16 ? ', fp16 sì' : ', fp16 no'})` : ''}`,
    `CPU: ${d.cores || '?'} core, ${d.threads} thread${d.isolated ? '' : ' (isolamento non attivo)'}`,
    `Schermo: ${d.screen}`,
  ];
  lines.splice(2, 0, `WebNN (Neural Engine dal browser): ${d.webnn ? 'SÌ, da provare' : 'NO'}`);
  if (!d.webgpu) lines.push('Senza WebGPU si prova solo la CPU: serve iOS 26 o più recente.');
  $('dev').textContent = lines.join('\n');
}

// ------------------------------------------------------------------ models
async function modelBytes(m, onProgress) {
  const url = `/m/${m.id}.onnx?v=${m.bytes}`;
  let cache = null;
  try { cache = self.caches ? await caches.open(CACHE) : null; } catch (e) { cache = null; }
  const hit = cache ? await cache.match(url).catch(() => null) : null;
  if (hit) {
    const b = new Uint8Array(await hit.arrayBuffer());
    if (b.length === m.bytes) return { buf: b, cached: true };
    await cache.delete(url).catch(() => {});
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error('download ' + resp.status);
  const buf = new Uint8Array(m.bytes);  // a single copy: no list of chunks, no Blob
  const reader = resp.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > buf.length) throw new Error('il file del modello non è quello atteso');
    buf.set(value, got);
    got += value.length;
    onProgress(got / m.bytes);
  }
  if (got !== buf.length) throw new Error('download incompleto');
  if (cache) await cache.put(url, new Response(buf)).catch(() => {});
  return { buf, cached: false };
}

async function openSession(m, ep, note) {
  const t0 = performance.now();
  const { buf, cached } = await modelBytes(m, (p) => note(`scarico ${m.label}: ${Math.round(p * 100)}%`));
  const dl = performance.now() - t0;
  note(`carico ${m.label} su ${epName(ep)}…`);
  const first = sessionsMade === 0;  // the first one also starts the engine (and may download it)
  let err = null;
  // some fp16 graphs break under the most aggressive rewrites: the manifest says so, or we retry gentler
  for (const opt of m.opt ? [m.opt] : ['all', 'basic']) {
    const opts = { executionProviders: [epSpec(ep)], graphOptimizationLevel: opt, logSeverityLevel: 3 };
    if (ep === 'wasm') Object.assign(opts, { enableCpuMemArena: false, enableMemPattern: false });
    try {
      const t1 = performance.now();
      const sess = await ort.InferenceSession.create(buf, opts);
      sessionsMade++;
      return { sess, load: performance.now() - t1, dl, cached, opt, first };
    } catch (e) { err = e; }
  }
  throw err;
}

// --------------------------------------------------------- pre/post-process
const work = document.createElement('canvas');
const wctx = work.getContext('2d', { willReadFrequently: true });
const inputs = new Map();  // one input buffer per size, reused frame after frame

function toTensor(S) {
  const px = wctx.getImageData(0, 0, S, S).data;
  const n = S * S;
  let f = inputs.get(S);
  if (!f) { f = new Float32Array(3 * n); inputs.set(S, f); }
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    f[i] = px[j] / 255; f[i + n] = px[j + 1] / 255; f[i + 2 * n] = px[j + 2] / 255;
  }
  return new ort.Tensor('float32', f, [1, 3, S, S]);
}

// whole frame, aspect kept, grey bands (as Ultralytics and open-image-models do)
function letterbox(src, sw, sh, S) {
  if (work.width !== S || work.height !== S) { work.width = S; work.height = S; }
  const r = Math.min(S / sw, S / sh);
  const nw = Math.round(sw * r), nh = Math.round(sh * r);
  const dx = Math.round((S - nw) / 2), dy = Math.round((S - nh) / 2);
  wctx.fillStyle = 'rgb(114,114,114)';
  wctx.fillRect(0, 0, S, S);
  wctx.drawImage(src, 0, 0, sw, sh, dx, dy, nw, nh);
  return { t: toTensor(S), r, dx, dy };
}

// one box, short side resized then centre-cropped (CLIP preprocessing)
function cropTensor(src, b, S) {
  if (work.width !== S || work.height !== S) { work.width = S; work.height = S; }
  const w = b[2] - b[0], h = b[3] - b[1], s = Math.min(w, h);
  wctx.drawImage(src, b[0] + (w - s) / 2, b[1] + (h - s) / 2, s, s, 0, 0, S, S);
  return { t: toTensor(S) };
}

function nms(boxes, iou = 0.5) {
  boxes.sort((a, b) => b.s - a.s);
  const keep = [];
  for (const b of boxes) {
    let ok = true;
    for (const k of keep) {
      if (k.c !== b.c) continue;
      const ix = Math.max(0, Math.min(k.b[2], b.b[2]) - Math.max(k.b[0], b.b[0]));
      const iy = Math.max(0, Math.min(k.b[3], b.b[3]) - Math.max(k.b[1], b.b[1]));
      const inter = ix * iy;
      const u = (k.b[2] - k.b[0]) * (k.b[3] - k.b[1]) + (b.b[2] - b.b[0]) * (b.b[3] - b.b[1]) - inter;
      if (inter / u > iou) { ok = false; break; }
    }
    if (ok) keep.push(b);
  }
  return keep;
}

// YOLO11 output [1, 84, N]: cx, cy, w, h then 80 class scores, input pixels
function decodeYolo(o, lb, conf = 0.35) {
  const d = o.data, N = o.dims[2], C = o.dims[1] - 4;
  const best = new Float32Array(N), cls = new Int16Array(N);
  for (let c = 0; c < C; c++) {
    const base = (4 + c) * N;
    for (let i = 0; i < N; i++) { const v = d[base + i]; if (v > best[i]) { best[i] = v; cls[i] = c; } }
  }
  const out = [];
  for (let i = 0; i < N; i++) {
    if (best[i] < conf) continue;
    const cx = d[i], cy = d[N + i], w = d[2 * N + i], h = d[3 * N + i];
    out.push({ c: cls[i], s: best[i], b: [(cx - w / 2 - lb.dx) / lb.r, (cy - h / 2 - lb.dy) / lb.r,
      (cx + w / 2 - lb.dx) / lb.r, (cy + h / 2 - lb.dy) / lb.r] });
  }
  return nms(out);
}

// plate output [K, 7]: batch, x1, y1, x2, y2, class, score (NMS already done)
function decodePlate(o, lb, conf = 0.25) {
  const d = o.data, K = o.dims[0], out = [];
  for (let k = 0; k < K; k++) {
    const s = d[k * 7 + 6];
    if (s < conf) continue;
    out.push({ c: 0, s, b: [(d[k * 7 + 1] - lb.dx) / lb.r, (d[k * 7 + 2] - lb.dy) / lb.r,
      (d[k * 7 + 3] - lb.dx) / lb.r, (d[k * 7 + 4] - lb.dy) / lb.r] });
  }
  return out;
}

async function infer(sess, m, src, sw, sh, box) {
  const a = performance.now();
  const lb = m.kind === 'clip' ? cropTensor(src, box || [0, 0, sw, sh], m.size) : letterbox(src, sw, sh, m.size);
  const b = performance.now();
  const res = await sess.run({ [sess.inputNames[0]]: lb.t });
  const c = performance.now();
  const o = res[sess.outputNames[0]];
  const dets = m.kind === 'yolo' ? decodeYolo(o, lb) : m.kind === 'plate' ? decodePlate(o, lb) : [];
  const d = performance.now();
  for (const k in res) if (res[k].dispose) res[k].dispose();
  return { dets, pre: b - a, run: c - b, post: d - c };
}

// ------------------------------------------------------------------ camera
async function openCamera() {
  if (stream && stream.active) return stream;
  stream = await navigator.mediaDevices.getUserMedia({ audio: false,
    video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } } });
  const v = $('camvid') || Object.assign(document.createElement('video'), { id: 'camvid', muted: true, playsInline: true });
  v.setAttribute('playsinline', '');
  v.style.cssText = 'position:fixed;left:-10px;top:-10px;width:2px;height:2px;opacity:0';
  if (!v.isConnected) document.body.appendChild(v);
  v.srcObject = stream;
  await v.play();
  while (!v.videoWidth) await sleepFrame();
  return stream;
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
}

// iOS gives black frames for a moment after the camera starts: wait for a real picture
async function waitForPicture(v) {
  const c = document.createElement('canvas');
  c.width = 32; c.height = 18;
  const x = c.getContext('2d', { willReadFrequently: true });
  const t0 = performance.now();
  let luma = 0;
  while (performance.now() - t0 < 3000) {
    await sleep(150);
    x.drawImage(v, 0, 0, 32, 18);
    const d = x.getImageData(0, 0, 32, 18).data;
    let s = 0;
    for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2];
    luma = s / (3 * 32 * 18);
    if (luma > 12 && performance.now() - t0 > 700) break;
  }
  return luma;
}

function fakePicture(c) {
  c.width = 1280; c.height = 720;
  const x = c.getContext('2d');
  const g = x.createLinearGradient(0, 0, 1280, 720);
  g.addColorStop(0, '#345'); g.addColorStop(1, '#b96');
  x.fillStyle = g; x.fillRect(0, 0, 1280, 720);
}

// one picture from the camera, used by every speed test (also after a reload)
async function captureStill() {
  const c = document.createElement('canvas');
  let cam = true, luma = null;
  try {
    await openCamera();
    const v = $('camvid');
    luma = await waitForPicture(v);
    c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext('2d').drawImage(v, 0, 0);
  } catch (e) {
    cam = false;
    fakePicture(c);
  }
  stopCamera();
  st.still = { cam, w: c.width, h: c.height, luma: luma == null ? null : Math.round(luma) };
  try { localStorage.setItem(STILL, JSON.stringify({ cam, url: c.toDataURL('image/jpeg', 0.85) })); } catch (e) { /* too big */ }
  return cam;
}

async function stillFrame() {
  const c = document.createElement('canvas');
  try {
    const s = JSON.parse(localStorage.getItem(STILL) || 'null');
    if (s && s.url) {
      const img = new Image();
      img.src = s.url;
      await img.decode();
      c.width = img.naturalWidth; c.height = img.naturalHeight;
      c.getContext('2d').drawImage(img, 0, 0);
      return { img: c, w: c.width, h: c.height, cam: !!s.cam };
    }
  } catch (e) { /* no picture saved: a synthetic one measures speed just as well */ }
  fakePicture(c);
  return { img: c, w: 1280, h: 720, cam: false };
}

// ------------------------------------------------------------ 1: speed tests
function addRow(r) {
  const tr = document.createElement('tr');
  const cells = r.error
    ? [label(r.id), epName(r.ep), { t: r.error, span: 5, cls: 'bad' }]
    : [label(r.id), epName(r.ep), ms(r.load), ms(r.pre), ms(r.run), ms(r.run_p90),
      { t: r.fps.toFixed(1) + (r.note ? ' *' : ''), cls: r.note ? 'warn' : r.fps >= 15 ? 'good' : r.fps >= 6 ? 'warn' : 'bad' }];
  for (const c of cells) {
    const td = document.createElement('td');
    if (typeof c === 'object') { td.textContent = c.t; td.className = c.cls; if (c.span) td.colSpan = c.span; } else td.textContent = c;
    tr.appendChild(td);
  }
  $('tbl').tBodies[0].appendChild(tr);
}

async function microOne(m, ep, frame) {
  const r = { id: m.id, ep, size: m.size, kind: m.kind };
  wentHidden = false;
  try {
    const s = await openSession(m, ep, (t) => status(t));
    Object.assign(r, { load: s.load, dl_ms: Math.round(s.dl), cached: s.cached, opt: s.opt, first: s.first,
      threads: ort.env.wasm.numThreads });
    status(`provo ${m.label} su ${epName(ep)}…`);
    const pre = [], run = [], post = [];
    const box = [frame.w * 0.3, frame.h * 0.3, frame.w * 0.7, frame.h * 0.9];
    let t0 = performance.now();
    for (let i = 0; i < WARM + RUNS; i++) {
      if (i === WARM) t0 = performance.now();
      const x = await infer(s.sess, m, frame.img, frame.w, frame.h, box);
      if (i >= WARM) { pre.push(x.pre); run.push(x.run); post.push(x.post); r.dets = x.dets.length; }
      if (i >= WARM + 4 && performance.now() - t0 > MAX_RUN_MS) break;  // slow model: enough samples
    }
    await s.sess.release();
    Object.assign(r, { n: run.length, pre: med(pre), run: med(run), run_p90: p90(run), post: med(post) });
    r.fps = 1000 / (r.pre + r.run + r.post);
    if (wentHidden) r.note = 'app in background durante il test: tempi non affidabili';
  } catch (e) {
    r.error = errText(e);
  }
  return r;
}

async function microStart() {
  const eps = EPS.filter((e) => $('ep-' + e) && $('ep-' + e).checked && usable(e));
  const chosen = manifest.filter((m) => $('m-' + m.id) && $('m-' + m.id).checked);
  if (!eps.length || !chosen.length) { status('Scegli almeno un modello e un motore.', 'warn'); return; }
  const done = new Set(st.micro.map((r) => r.id + '|' + r.ep));
  const queue = [];
  for (const ep of eps) {
    for (const m of chosen) if (!done.has(m.id + '|' + ep) && !(m.half && ep === 'wasm')) queue.push({ id: m.id, ep });
  }
  if (!queue.length) {
    status(eps.every((e) => e === 'wasm') && chosen.every((m) => m.half) ? 'I modelli fp16 si provano solo su GPU e NPU.'
      : 'Questi test sono già nella tabella. Per rifarli: RICOMINCIA DA ZERO.', 'warn');
    return;
  }
  status('Scatto una foto con la fotocamera: tutti i test useranno quella. Inquadra una strada o delle auto.');
  if (!await captureStill()) status("Fotocamera non disponibile: uso un'immagine finta (la velocità vale lo stesso).", 'warn');
  st.queue = queue;
  st.queueAt = Date.now();
  save();
  return microQueue();
}

async function microQueue() {
  stopQueue = false;
  const frame = await stillFrame();
  while (st.queue.length && !stopQueue) {
    const job = st.queue[0];
    const m = manifest.find((x) => x.id === job.id);
    if (m) {
      st.pending = { kind: 'micro', id: job.id, ep: job.ep, at: Date.now() };
      st.queueAt = Date.now();
      save();
      const r = await microOne(m, job.ep, frame);
      st.pending = null;
      st.micro.push(r);
      addRow(r);
    }
    st.queue.shift();
    save();
    await send(true);
  }
  if (stopQueue) {
    st.queue = [];
    save();
    status('Serie fermata. I test fatti sono salvati e già sul PC.', 'warn');
  } else {
    status('Prova velocità finita: i risultati sono già sul PC. Ora la prova dal vivo.', 'good');
  }
}

// ------------------------------------------------------------- 2: live test
function soften(ctx, src, b, W, H) {  // privacy blur: average down then smooth back up
  const x = Math.max(0, b[0]), y = Math.max(0, b[1]);
  const w = Math.min(W, b[2]) - x, h = Math.min(H, b[3]) - y;
  if (w < 2 || h < 2) return;
  const cell = Math.max(1, Math.min(w, h) / 3);
  const sw = Math.max(1, Math.round(w / cell)), sh = Math.max(1, Math.round(h / cell));
  soften.c = soften.c || document.createElement('canvas');
  soften.c.width = sw; soften.c.height = sh;
  soften.c.getContext('2d').drawImage(src, x, y, w, h, 0, 0, sw, sh);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(soften.c, 0, 0, sw, sh, x, y, w, h);
}

const grow = (b, f) => {  // a box reused on the next frames: a bit larger, the car moves meanwhile
  const dx = (b[2] - b[0]) * f, dy = (b[3] - b[1]) * f;
  return [b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy];
};

function liveConfig() {
  return { det: $('l-det').value, plate: $('l-plate').value || '', clip: $('l-clip').checked,
    every: $('l-every') ? Number($('l-every').value) : 1, ep: $('l-ep').value, secs: Number($('l-dur').value) };
}

async function liveStart() {
  const cfg = liveConfig();
  if (!usable(cfg.ep)) { status(`${epName(cfg.ep)} non disponibile su questo telefono: scegli un altro motore.`, 'warn'); return; }
  const half = manifest.filter((m) => m.half).map((m) => m.id);
  if (cfg.ep === 'wasm' && (half.includes(cfg.det) || half.includes(cfg.plate))) {
    status('I modelli fp16 si provano solo su GPU e NPU.', 'warn');
    return;
  }
  return liveRun(cfg);
}

async function liveRun(cfg) {
  const det = manifest.find((m) => m.id === cfg.det) || manifest.find((m) => m.kind === 'yolo');
  const plate = cfg.plate ? manifest.find((m) => m.id === cfg.plate) : null;
  const clip = cfg.clip ? (manifest.find((m) => m.kind === 'clip' && !m.half === !det.half)  // same precision as the objects
    || manifest.find((m) => m.kind === 'clip')) : null;
  const { ep, secs } = cfg;
  const run = { det: det.id, plate: plate ? plate.id : null, clip: clip ? clip.id : null, ep, secs,
    plate_every: plate ? Math.max(1, cfg.every || 1) : null, started: new Date().toISOString(), series: [], clip_ms: [] };
  st.pending = { kind: 'live', at: Date.now(), run };
  save();
  wentHidden = false;
  stopLive = false;
  const sessions = [];
  try {
    await openCamera();
    const v = $('camvid');
    run.cam = `${v.videoWidth}x${v.videoHeight}`;
    for (const m of [det, plate, clip].filter(Boolean)) sessions.push({ m, ...(await openSession(m, ep, (t) => status(t))) });
    run.threads = ort.env.wasm.numThreads;
    await liveLoop(run, v, ...[det, plate, clip].map((m) => m && sessions.find((s) => s.m === m)));
  } catch (e) {
    run.error = errText(e);
  }
  for (const s of sessions) await s.sess.release().catch(() => {});
  stopCamera();
  st.pending = null;
  delete run.clip_ms;
  if (wentHidden) run.note = 'interrotta: app in background o schermo bloccato';
  else if (run.seconds != null && run.seconds < secs - 1) run.note = 'fermata a mano';
  st.live.push(run);
  save();
  showLives();
  send(true);
  if (run.error) status('Errore nella prova dal vivo: ' + run.error, 'bad');
  else {
    const drop = run.first != null ? ` (inizio ${run.first} → fine ${run.last} FPS)` : '';
    status(`Prova finita: ${run.fps} FPS medi${drop}. Il risultato è già sul PC.`, run.note ? 'warn' : 'good');
  }
}

async function liveLoop(run, v, sDet, sPlate, sClip) {
  const view = $('view'), ctx = view.getContext('2d');
  view.width = v.videoWidth; view.height = v.videoHeight; view.hidden = false;
  const frame = document.createElement('canvas');
  frame.width = v.videoWidth; frame.height = v.videoHeight;
  const fctx = frame.getContext('2d');
  const W = frame.width, H = frame.height;
  status('Preparo la GPU…');  // the first runs compile shaders: kept out of the measurement
  fctx.drawImage(v, 0, 0, W, H);
  for (let i = 0; i < 2; i++) {
    for (const s of [sDet, sPlate, sClip].filter(Boolean)) await infer(s.sess, s.m, frame, W, H, [W * 0.3, H * 0.3, W * 0.7, H * 0.9]);
  }
  status('Prova dal vivo in corso: inquadra una strada o delle auto, senza toccare il telefono.');
  const every = run.plate_every || 1;
  const t0 = performance.now();
  let winStart = t0, winN = 0, lastClip = 0, n = 0, lastStat = 0, detSum = 0, lastPlates = [];
  const tDet = [], tPlate = [];
  while (!stopLive && performance.now() - t0 < run.secs * 1000) {
    fctx.drawImage(v, 0, 0, W, H);
    const a = await infer(sDet.sess, sDet.m, frame, W, H);
    tDet.push(a.pre + a.run + a.post);
    detSum += a.dets.length;
    let plates = [];
    if (sPlate) {
      if (n % every === 0) {
        const p = await infer(sPlate.sess, sPlate.m, frame, W, H);
        tPlate.push(p.pre + p.run + p.post);
        plates = lastPlates = p.dets;
      } else {
        plates = lastPlates.map((q) => ({ ...q, b: grow(q.b, 0.15) }));
      }
    }
    ctx.drawImage(frame, 0, 0);
    for (const p of plates) soften(ctx, frame, p.b, W, H);
    for (const d of a.dets) {  // faces: head area of each person, same rule as the PC (privacy.py)
      if (d.c !== 0) continue;
      const bw = d.b[2] - d.b[0], bh = d.b[3] - d.b[1];
      const hh = Math.min(bh, Math.max(bh * 0.22, bw * 0.75));
      const ex = bw * 0.08, ey = hh * 0.10;
      soften(ctx, frame, [d.b[0] - ex, d.b[1] - ey, d.b[2] + ex, d.b[1] + hh + ey], W, H);
    }
    ctx.lineWidth = 3; ctx.font = '600 22px ui-monospace, Menlo, monospace';
    for (const d of a.dets) {
      ctx.strokeStyle = VEHICLES.has(d.c) ? '#43d6ff' : d.c === 0 ? '#ffa043' : '#c58bff';
      ctx.strokeRect(d.b[0], d.b[1], d.b[2] - d.b[0], d.b[3] - d.b[1]);
      ctx.fillStyle = ctx.strokeStyle;
      ctx.fillText(`${COCO[d.c].toUpperCase()} ${Math.round(d.s * 100)}%`, d.b[0] + 4, Math.max(22, d.b[1] - 6));
    }
    const now = performance.now();
    if (sClip && now - lastClip > 1000) {  // make/model: largest vehicle, once a second
      const area = (x) => (x.b[2] - x.b[0]) * (x.b[3] - x.b[1]);
      const car = a.dets.filter((d) => VEHICLES.has(d.c)).sort((x, y) => area(y) - area(x))[0];
      if (car) {
        const b = [Math.max(0, car.b[0]), Math.max(0, car.b[1]), Math.min(W, car.b[2]), Math.min(H, car.b[3])];
        if (b[2] - b[0] > 24 && b[3] - b[1] > 24) {
          const c = await infer(sClip.sess, sClip.m, frame, W, H, b);
          run.clip_ms.push(c.pre + c.run + c.post);
        }
      }
      lastClip = now;
    }
    n++; winN++;
    if (now - winStart >= 5000) {
      run.series.push({ t: Math.round((now - t0) / 1000), fps: +(winN * 1000 / (now - winStart)).toFixed(1) });
      winStart = now; winN = 0;
      save();  // if iOS kills the page, what was measured so far is not lost
    }
    if (now - lastStat > 500) {
      const el = (now - t0) / 1000;
      $('livestat').textContent = [
        `${Math.round(el)} / ${run.secs} s   ${(n / el).toFixed(1)} FPS medi   ${a.dets.length} oggetti   ${plates.length} targhe`,
        `oggetti ${ms(med(tDet.slice(-30)))} ms   targhe ${sPlate ? ms(med(tPlate.slice(-30))) + ' ms' + (every > 1 ? ` (ogni ${every})` : '') : '—'}   marca/modello ${run.clip_ms.length ? ms(med(run.clip_ms.slice(-10))) + ' ms' : '—'}`,
        'FPS ogni 5 s: ' + run.series.map((s) => s.fps).join(' '),
      ].join('\n');
      lastStat = now;
    }
    await yieldNow();
  }
  const el = (performance.now() - t0) / 1000;
  Object.assign(run, { seconds: +el.toFixed(1), frames: n, fps: +(n / Math.max(el, 0.001)).toFixed(1),
    dets_avg: n ? +(detSum / n).toFixed(1) : 0, det_ms: med(tDet), det_p90: p90(tDet),
    plate_ms: tPlate.length ? med(tPlate) : null, clip_med: run.clip_ms.length ? med(run.clip_ms) : null });
  const f = run.series.map((s) => s.fps);
  if (f.length >= 4) {  // first quarter vs last quarter: does the phone slow down as it warms up?
    const k = Math.max(1, Math.floor(f.length / 4));
    run.first = +(f.slice(0, k).reduce((x, y) => x + y) / k).toFixed(1);
    run.last = +(f.slice(-k).reduce((x, y) => x + y) / k).toFixed(1);
  }
}

function liveLine(r) {
  const parts = [label(r.det)];
  if (r.plate) parts.push(label(r.plate) + (r.plate_every > 1 ? ` ogni ${r.plate_every}` : ''));
  if (r.clip) parts.push('marca/modello');
  const head = `${parts.join(' + ')} · ${epName(r.ep)}`;
  if (r.crash || r.error) return `${head} → ${r.error}`;
  const drop = r.first != null ? ` (inizio ${r.first} → fine ${r.last})` : '';
  return `${head} · ${r.seconds} s → ${r.fps} FPS medi${drop}${r.note ? ' · ' + r.note : ''}`;
}

function showLives() {
  $('lives').textContent = st.live.length ? 'PROVE DAL VIVO FATTE\n' + st.live.map(liveLine).join('\n') : '';
}

// ------------------------------------------------------------------- setup
function setButtons() {
  $('micro').textContent = running === 'micro' ? 'FERMA LA SERIE' : 'AVVIA PROVA VELOCITÀ';
  $('micro').classList.toggle('stop', running === 'micro');
  $('live').textContent = running === 'live' ? 'FERMA LA PROVA' : 'AVVIA PROVA DAL VIVO';
  $('live').classList.toggle('stop', running === 'live');
  $('micro').disabled = busy && running !== 'micro';
  $('live').disabled = busy && running !== 'live';
  $('send').disabled = busy;
  $('reset').disabled = busy;
}

async function runTask(kind, fn, ...args) {
  busy = true; running = kind;
  setButtons();
  keepAwake();
  try { await fn(...args); } catch (e) { status('Errore: ' + errText(e), 'bad'); }
  busy = false; running = '';
  setButtons();
}

function ensureUi() {  // elements the first version of the page did not have
  if (!$('lives')) { const p = document.createElement('pre'); p.id = 'lives'; $('livestat').after(p); }
  if (!$('awake')) { const d = document.createElement('div'); d.id = 'awake'; $('dev').after(d); }
  if (!$('reset')) {
    const b = document.createElement('button');
    b.id = 'reset'; b.textContent = 'RICOMINCIA DA ZERO';
    b.style.borderColor = 'rgba(255,255,255,.3)';
    $('status').after(b);
  }
}

function recoverCrash() {
  const p = st.pending;
  st.pending = null;
  const secs = Math.round((Date.now() - (p.at || Date.now())) / 1000);
  const why = p.left ? 'ricaricata o chiusa a mano' : p.hidden ? 'chiusa mentre eri in un\'altra app o a schermo bloccato'
    : 'ricaricata da iOS (memoria finita?)';
  let msg = '';
  if (p.kind === 'micro') {
    st.micro.push({ id: p.id, ep: p.ep, crash: true, hidden: !!p.hidden, error: `PAGINA ${why.toUpperCase()} DOPO ${secs} s` });
    st.queue = st.queue.filter((j) => !(j.id === p.id && j.ep === p.ep));
    msg = `La pagina si è ricaricata durante ${label(p.id)} su ${epName(p.ep)}: l'ho segnato. `;
  } else if (p.kind === 'live' && p.run) {
    const r = { ...p.run, crash: true, hidden: !!p.hidden, error: `pagina ${why} dopo ${secs} s` };
    delete r.clip_ms;
    st.live.push(r);
    msg = `La pagina si è ricaricata durante la prova dal vivo, dopo ${secs} s: l'ho segnato. `;
  }
  save();
  return msg;
}

async function init() {
  ensureUi();
  st = restore() || newState();
  st.device = await deviceInfo();
  showDevice(st.device);
  keepAwake();
  for (const k of OLD_STORES) localStorage.removeItem(k);
  $('ep-wasm').checked = false;  // CPU: slower and heavier, only for comparison
  if ($('ep-webnn')) {  // the Neural Engine is reachable from a page only through WebNN, if the browser has it
    $('ep-webnn').disabled = !st.device.webnn;
    $('ep-webnn').checked = !!st.device.webnn;
    const o = [...$('l-ep').options].find((x) => x.value === 'webnn');
    if (o) o.disabled = !st.device.webnn;
  }
  if (!st.device.webgpu) { $('ep-webgpu').checked = false; $('ep-webgpu').disabled = true; $('ep-wasm').checked = true; $('l-ep').value = 'wasm'; }
  const r = await fetch('/bench/manifest.json?' + Q);
  if (!r.ok) { status(r.status === 403 ? "Chiave errata: usa l'indirizzo completo stampato sul PC." : 'PC non raggiungibile', 'bad'); return; }
  manifest = (await r.json()).models;
  for (const m of manifest) {
    const l = document.createElement('label');
    l.innerHTML = `<input type="checkbox" id="m-${m.id}"${m.on ? ' checked' : ''}> <span>${m.label} <span class="dim">${mb(m.bytes)}</span></span>`;
    $('models').appendChild(l);
  }
  for (const m of manifest.filter((x) => x.kind === 'yolo')) $('l-det').add(new Option(m.label, m.id));
  $('l-plate').add(new Option('nessuna', ''));
  for (const m of manifest.filter((x) => x.kind === 'plate')) $('l-plate').add(new Option(m.label, m.id));
  $('l-plate').value = 'plate_t_384';
  const crashMsg = st.pending ? recoverCrash() : '';  // a test was running when the page died
  for (const x of st.micro) addRow(x);
  showLives();
  if (crashMsg || st.micro.length || st.live.length) send(true);

  $('micro').onclick = () => {
    if (busy) {
      if (running === 'micro') { stopQueue = true; status('Mi fermo dopo questo test…', 'warn'); }
      return;
    }
    runTask('micro', microStart);
  };
  $('live').onclick = () => {
    if (busy) { if (running === 'live') stopLive = true; return; }
    runTask('live', liveStart);
  };
  $('send').onclick = () => { if (!busy) runTask('send', send); };
  $('reset').onclick = () => {
    if (busy) return;
    localStorage.removeItem(STORE);
    localStorage.removeItem(STILL);
    location.reload();
  };
  setButtons();

  if (st.queue.length && Date.now() - (st.queueAt || 0) < 10 * 60000) {
    status(crashMsg + `Continuo la serie: ${st.queue.length} test rimasti…`, crashMsg ? 'warn' : '');
    runTask('micro', microQueue);
  } else {
    if (st.queue.length) { st.queue = []; save(); }
    const restored = st.micro.length || st.live.length ? 'Risultati precedenti ripristinati (sono già sul PC). ' : '';
    status(crashMsg + restored + 'Pronto.', crashMsg ? 'warn' : '');
  }
}

init().catch((e) => status('Errore: ' + errText(e), 'bad'));
