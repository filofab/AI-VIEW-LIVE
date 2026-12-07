"""Phone <-> PC over HTTP.

Two ways to use the phone:

* viewer (``live --serve``): the PC streams the processed video as MJPEG
  (multipart/x-mixed-replace), which Safari shows in a plain <img>;
* camera + screen (``live --source phone``): the web app in ``aiview/web``
  opens the phone camera and uploads each frame as a JPEG (POST /frame). The
  answer to each upload is the analysis of that frame (JSON: objects, cards,
  areas to blur, counters...). The phone draws the interface itself over its
  own camera picture, so it stays sharp and fluid, and records the result.
  Safari only gives the camera to https pages, so in this mode the server is
  published through ``tailscale serve`` (see tailscale.py).

Every URL that carries data needs the access key (``?k=...``).

``aiview.py bench`` uses the same server for a third page, ``/bench``: the
phone runs the models itself in Safari (onnxruntime-web) to measure whether it
could work without the PC. Model files and the runtime are public code and
weights, served without the key.
"""

from __future__ import annotations

import json
import math
import queue
import secrets
import shutil
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

COMMANDS = {"rec", "hud", "shot", "cloud_on", "cloud_off"}
MAX_UPLOAD = 10 * 1024 * 1024  # bytes per uploaded frame
WEB_DIR = Path(__file__).resolve().parent / "web"
STATIC = {"/app.js": "application/javascript; charset=utf-8", "/app.css": "text/css; charset=utf-8"}
# cross-origin isolation: lets onnxruntime-web use several CPU threads on the bench page
ISOLATE = {"Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp",
           "Cross-Origin-Resource-Policy": "same-origin"}
MAX_BENCH_REPORT = 512 * 1024

class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return  # the phone reloaded the page or lost signal: nothing to report
        super().handle_error(request, client_address)


VIEWER_PAGE = """<!doctype html>
<html lang="it"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="AI VIEW">
<title>AI VIEW LIVE</title>
<style>
html,body{margin:0;height:100%;background:#000;overflow:hidden;-webkit-user-select:none;user-select:none}
#msg{position:fixed;top:45%;width:100%;text-align:center;color:#8a8a8a;font:15px -apple-system,system-ui,sans-serif}
#v{position:fixed;inset:0;width:100%;height:100%;object-fit:contain}
.bar{position:fixed;left:max(12px,env(safe-area-inset-left));bottom:max(12px,env(safe-area-inset-bottom));display:flex;gap:10px}
button{font:600 15px -apple-system,system-ui,sans-serif;color:#fff;background:rgba(15,15,15,.55);
 border:1px solid rgba(255,255,255,.35);border-radius:10px;padding:10px 14px;-webkit-tap-highlight-color:transparent}
button:active{background:rgba(255,255,255,.25)}
#rec{color:#ff5a5a}
</style></head><body>
<div id="msg">In attesa del video dal PC&hellip;</div>
<img id="v" alt="">
<div class="bar"><button id="rec">&#9679; REC</button><button id="hud">HUD</button><button id="shot">FOTO</button></div>
<script>
const k = new URLSearchParams(location.search).get('k') || '';
const v = document.getElementById('v');
function start(){ v.src = '/stream.mjpg?k=' + encodeURIComponent(k) + '&t=' + Date.now(); }
v.onerror = () => setTimeout(start, 1000);
document.addEventListener('visibilitychange', () => { if (!document.hidden) start(); });
for (const c of ['rec', 'hud', 'shot']) {
  document.getElementById(c).onclick = () =>
    fetch('/cmd?c=' + c + '&k=' + encodeURIComponent(k), {method: 'POST'}).catch(() => {});
}
start();
</script></body></html>"""


def load_or_create_token(path: Path) -> str:
    try:
        tok = path.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    except OSError:
        pass
    tok = secrets.token_urlsafe(6)
    path.write_text(tok, encoding="utf-8")
    return tok


def lan_addresses() -> list[str]:
    """IPv4 addresses of this PC on the local networks, primary one first."""
    ips: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the default route
        ips.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return [ip for ip in ips if not ip.startswith(("127.", "169.254."))]


class PhoneFeed:
    """Frames uploaded by the phone page, read by the live loop like a camera.

    Only the newest frame is kept (old ones are dropped, so latency stays low).
    The live loop hands back the analysis of each frame with ``set_result``;
    the upload that brought the frame waits for it and returns it to the phone.

    Timestamps come from the phone's clock, so network jitter does not disturb
    the speed estimate. They are mapped onto one increasing timeline: when the
    page is reloaded or the phone pauses (app in background), the timeline
    continues right after the last frame and ``discontinuities`` goes up, so
    the caller can reset tracking and speed.
    """

    label = "phone"
    max_gap = 1.0  # seconds without frames that count as a pause

    def __init__(self):
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self._id = 0
        self._taken = 0
        self._results: dict[int, bytes | None] = {}
        self._session: str | None = None
        self._offset = 0.0
        self._last_t = -1.0
        self._last_arrival = -1e9
        self._closed = False
        self.current_id = 0                         # id of the frame last returned by read()
        self.discontinuities = 0
        self.size: tuple[int, int] | None = None  # (w, h) of the last frame

    # ------------------------------------------------------- upload side
    def put(self, frame: np.ndarray, t_client: float | None, session: str = "") -> int:
        now = time.perf_counter()
        with self._cond:
            if t_client is None or not math.isfinite(t_client):
                t_client = now
            step = 1.0 / 30
            if session != self._session:
                if self._session is not None:
                    self.discontinuities += 1
                self._session = session
                start = self._last_t + step if self._last_t >= 0 else 0.0
                self._offset = start - t_client
            t = t_client + self._offset
            if self._last_t >= 0 and t - self._last_t > self.max_gap:
                self._offset -= (t - self._last_t) - step
                t = self._last_t + step
                self.discontinuities += 1
            if t <= self._last_t:
                t = self._last_t + 1e-3
            self._last_t = t
            if self._id > self._taken:          # replaced before the live loop saw it
                self._results[self._id] = None
            self._frame, self._t = frame, t
            self._id += 1
            self._last_arrival = now
            self.size = (frame.shape[1], frame.shape[0])
            self._cond.notify_all()
            return self._id

    def wait_taken(self, frame_id: int, timeout: float = 1.0) -> None:
        """Block until the live loop picked up this frame (or a newer one replaced it)."""
        with self._cond:
            self._cond.wait_for(
                lambda: self._closed or self._taken >= frame_id or self._id > frame_id, timeout)

    def wait_result(self, frame_id: int, timeout: float = 2.5) -> bytes | None:
        """The analysis of this frame, or None if it was skipped or took too long."""
        with self._cond:
            self._cond.wait_for(lambda: self._closed or frame_id in self._results, timeout)
            return self._results.pop(frame_id, None)

    def set_result(self, frame_id: int, payload: bytes) -> None:
        with self._cond:
            self._results[frame_id] = payload
            for k in [k for k in self._results if k < frame_id - 60]:  # nobody waiting any more
                self._results.pop(k)
            self._cond.notify_all()

    # --------------------------------------------------------- read side
    def read(self, timeout: float = 0.1):
        """(ok, frame, t) like FrameSource.read; ok is False if nothing new arrived."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._closed or self._id != self._taken, timeout):
                return False, None, 0.0
            if self._closed:
                return False, None, 0.0
            self._taken = self._id
            self.current_id = self._id
            self._cond.notify_all()
            return True, self._frame, self._t

    @property
    def connected(self) -> bool:
        return time.perf_counter() - self._last_arrival < 2.0

    def release(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class StreamServer:
    def __init__(self, port: int = 8080, quality: int = 70, max_width: int = 960,
                 token: str | None = None, host: str = "0.0.0.0",
                 phone: PhoneFeed | None = None, phone_cfg: dict | None = None,
                 gallery: Callable[[], list] | None = None,
                 crop: Callable[[int], bytes | None] | None = None,
                 on_gps: Callable[[dict], None] | None = None,
                 extra_files: dict[str, Path] | None = None,
                 bench: dict | None = None):
        self.quality = int(quality)
        self.max_width = int(max_width)
        self.token = token
        self.phone = phone
        self.gallery, self.crop, self.on_gps = gallery, crop, on_gps
        self.extra_files = extra_files or {}
        # bench: {"manifest": [model dicts], "on_result": callable(report dict)}
        self.bench = bench
        self.bench_ids = {m["id"] for m in bench["manifest"]} if bench else set()
        pc = phone_cfg or {}
        app_cfg = {"width": int(pc.get("width", 1920)), "height": int(pc.get("height", 1080)),
                   "upload_width": int(pc.get("upload_width", 1280)),
                   "fps": float(pc.get("fps", 30)), "quality": float(pc.get("jpeg_quality", 0.7)),
                   "title": str(pc.get("title", "AI VIEW // LIVE")),
                   "rec_mbps": float(pc.get("record_mbps", 10))}
        if phone is not None:
            html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
            cfg_js = json.dumps(app_cfg).replace("</", "<\\/")  # never closes the <script> tag
            self.page = html.replace("__CFG__", cfg_js).encode("utf-8")
        elif bench is not None:
            self.page = (WEB_DIR / "bench.html").read_bytes()
        else:
            self.page = VIEWER_PAGE.encode("utf-8")
        self.commands: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._jpeg: bytes | None = None
        self._jpeg_id = 0
        self._clients = 0
        self._closed = False

        self.host = host
        self.httpd = _QuietHTTPServer((host, port), self._handler_class())
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]  # actual port (port=0 picks a free one)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        threading.Thread(target=self._encode_loop, daemon=True).start()

    # ------------------------------------------------------------- public API
    @property
    def clients(self) -> int:
        return self._clients

    def urls(self) -> list[str]:
        q = f"/?k={self.token}" if self.token else "/"
        hosts = lan_addresses() if self.host in ("0.0.0.0", "") else [self.host]
        return [f"http://{ip}:{self.port}{q}" for ip in hosts]

    def publish(self, frame: np.ndarray) -> None:
        """Hand over the latest frame for the MJPEG viewers. Must not be modified afterwards."""
        with self._cond:
            self._frame = frame
            self._frame_id += 1
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self.phone is not None:
            self.phone.release()
        self.httpd.shutdown()
        self.httpd.server_close()

    # --------------------------------------------------------------- internals
    def _encode_loop(self) -> None:
        last = 0
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._closed or (self._frame_id != last and self._clients > 0))
                if self._closed:
                    return
                frame, last = self._frame, self._frame_id
            h, w = frame.shape[:2]
            if w > self.max_width:
                frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)),
                                   interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                with self._cond:
                    self._jpeg = buf.tobytes()
                    self._jpeg_id += 1
                    self._cond.notify_all()

    def _authorized(self, query: dict) -> bool:
        if not self.token:
            return True
        return secrets.compare_digest(query.get("k", [""])[0], self.token)

    def _stream_to(self, h: BaseHTTPRequestHandler) -> None:
        h.send_response(200)
        h.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        h.send_header("Cache-Control", "no-cache, no-store, private")
        h.send_header("Pragma", "no-cache")
        h.send_header("Connection", "close")
        h.end_headers()
        with self._cond:
            self._clients += 1
            self._cond.notify_all()
        last = 0
        try:
            while True:
                with self._cond:
                    got = self._cond.wait_for(lambda: self._closed or self._jpeg_id != last, timeout=5)
                    if self._closed:
                        break
                    if not got:
                        continue
                    data, last = self._jpeg, self._jpeg_id
                h.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data))
                h.wfile.write(data)
                h.wfile.write(b"\r\n")
        except OSError:  # client went away (BrokenPipe, ConnectionReset, ...)
            pass
        finally:
            with self._cond:
                self._clients -= 1

    def _handler_class(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the console quiet
                pass

            def _deny(self):
                self.send_response(403)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write("Chiave mancante o errata: usa l'indirizzo completo stampato sul PC.".encode())

            def _status(self, code: int):
                self.send_response(code)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()

            def _send(self, body: bytes, ctype: str, cache: str = "no-store", headers: dict | None = None):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", cache)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _send_file(self, path: Path, ctype: str, cache: str, headers: dict | None = None):
                """Large files (models, runtime) streamed from disk."""
                try:
                    f = open(path, "rb")
                except OSError:
                    return self._status(404)
                with f:
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(path.stat().st_size))
                    self.send_header("Cache-Control", cache)
                    for k, v in (headers or {}).items():
                        self.send_header(k, v)
                    self.end_headers()
                    shutil.copyfileobj(f, self.wfile, 1 << 20)

            def _bench_public(self, path: str) -> bool:
                """Bench code, runtime and model files: no data in them, no key needed
                (onnxruntime-web fetches its own files and cannot add the key)."""
                from .webmodels import ORT_DIR, ORT_FILES, model_path
                if path == "/bench.js":
                    self._send((WEB_DIR / "bench.js").read_bytes(), "text/javascript; charset=utf-8",
                               "no-cache", ISOLATE)
                elif path.startswith("/ort/") and path[5:] in ORT_FILES:
                    self._send_file(ORT_DIR / path[5:], ORT_FILES[path[5:]], "public, max-age=604800", ISOLATE)
                elif path.startswith("/m/") and path.endswith(".onnx") and path[3:-5] in server.bench_ids:
                    self._send_file(model_path(path[3:-5]), "application/octet-stream", "public, max-age=86400",
                                    ISOLATE)
                else:
                    return False
                return True

            def _read_body(self, limit: int) -> bytes | None:
                """Request body (Content-Length or chunked); None if over the limit."""
                if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                    parts, total = [], 0
                    while True:
                        size = int(self.rfile.readline(100).split(b";")[0].strip() or b"0", 16)
                        if size == 0:
                            while self.rfile.readline(1024) not in (b"\r\n", b"\n", b""):
                                pass
                            return b"".join(parts)
                        total += size
                        if total > limit:
                            return None
                        parts.append(self.rfile.read(size))
                        self.rfile.readline(10)
                n = int(self.headers.get("Content-Length") or 0)
                if n > limit:
                    return None
                return self.rfile.read(n) if n > 0 else b""

            def do_GET(self):
                u = urlparse(self.path)
                q = parse_qs(u.query)
                if u.path == "/favicon.ico":
                    return self._status(404)
                if u.path in STATIC and server.phone is not None:  # app code, no data in it
                    return self._send((WEB_DIR / u.path[1:]).read_bytes(), STATIC[u.path], "no-cache")
                if server.bench is not None and self._bench_public(u.path):
                    return
                if not server._authorized(q):
                    return self._deny()
                if server.bench is not None and u.path in ("/", "/bench"):
                    self._send(server.page, "text/html; charset=utf-8", "no-store", ISOLATE)
                elif server.bench is not None and u.path == "/bench/manifest.json":
                    from .webmodels import ORT_VERSION
                    body = json.dumps({"models": server.bench["manifest"], "ort": ORT_VERSION}).encode("utf-8")
                    self._send(body, "application/json", "no-store", ISOLATE)
                elif u.path == "/":
                    self._send(server.page, "text/html; charset=utf-8")
                elif u.path == "/stream.mjpg":
                    server._stream_to(self)
                elif u.path == "/gallery.json" and server.gallery is not None:
                    self._send(json.dumps(server.gallery()).encode("utf-8"), "application/json")
                elif u.path.startswith("/crop/") and u.path.endswith(".jpg") and server.crop is not None:
                    try:
                        data = server.crop(int(u.path[6:-4]))
                    except ValueError:
                        data = None
                    if data is None:
                        return self._status(404)
                    self._send(data, "image/jpeg", "private, max-age=600")
                elif u.path in server.extra_files:
                    p = Path(server.extra_files[u.path])
                    ctype = "video/mp4" if p.suffix == ".mp4" else "application/octet-stream"
                    self._send(p.read_bytes(), ctype)
                else:
                    self._status(404)

            def _drain(self):
                """Read and drop an unread request body before refusing it: on Windows
                closing a socket with unread data resets the connection, and the phone
                would see a network error instead of the refusal."""
                try:
                    self._read_body(MAX_UPLOAD)
                except (ValueError, OSError):
                    pass

            def do_POST(self):
                u = urlparse(self.path)
                q = parse_qs(u.query)
                if not server._authorized(q):
                    self._drain()
                    return self._deny()
                if u.path == "/cmd":
                    c = q.get("c", [""])[0]
                    if c not in COMMANDS:
                        return self._status(400)
                    server.commands.put(c)
                    return self._status(204)
                if u.path == "/bench/result" and server.bench is not None:
                    body = self._read_body(MAX_BENCH_REPORT)
                    if body is None:
                        return self._status(413)
                    try:
                        report = json.loads(body)
                    except ValueError:
                        return self._status(400)
                    if not isinstance(report, dict):
                        return self._status(400)
                    server.bench["on_result"](report)
                    return self._status(204)
                if u.path == "/gps":
                    body = self._read_body(4096)
                    try:
                        fix = json.loads(body or b"{}")
                        fix = {k: (float(fix[k]) if fix.get(k) is not None else None)
                               for k in ("lat", "lon", "acc", "speed", "heading")}
                    except (ValueError, TypeError, KeyError):
                        return self._status(400)
                    if server.on_gps is not None and fix["lat"] is not None and fix["lon"] is not None:
                        server.on_gps(fix)
                    return self._status(204)
                if u.path == "/frame":
                    if server.phone is None:
                        self._drain()
                        return self._status(404)
                    try:
                        body = self._read_body(MAX_UPLOAD)
                    except ValueError:
                        return self._status(400)
                    if body is None:
                        return self._status(413)
                    frame = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if body else None
                    if frame is None:
                        return self._status(400)
                    try:
                        t = float(q.get("t", ["nan"])[0])
                    except ValueError:
                        t = float("nan")
                    fid = server.phone.put(frame, t, q.get("s", [""])[0][:32])
                    result = server.phone.wait_result(fid)
                    if result is None:
                        return self._status(204)  # skipped: the phone fills the gap itself
                    return self._send(result, "application/json")
                self._drain()
                self._status(404)

        return Handler
