"""The phone link: key check, page, MJPEG frames, commands, frames uploaded by
the phone and the analysis sent back, gallery and GPS."""

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aiview.stream import PhoneFeed, StreamServer  # noqa: E402


@pytest.fixture
def server():
    srv = StreamServer(port=0, host="127.0.0.1", token="abc", max_width=960)
    stop = threading.Event()

    def feed():
        i = 0
        while not stop.is_set():
            srv.publish(np.full((720, 1280, 3), i % 250, np.uint8))
            i += 1
            time.sleep(0.02)

    threading.Thread(target=feed, daemon=True).start()
    yield srv, f"http://127.0.0.1:{srv.port}"
    stop.set()
    srv.close()


def _read_part(resp):
    line = resp.readline()
    while line.strip() != b"--frame":
        line = resp.readline()
    headers = {}
    while True:
        line = resp.readline().strip()
        if not line:
            break
        k, v = line.split(b":", 1)
        headers[k.strip().lower()] = v.strip()
    data = resp.read(int(headers[b"content-length"]))
    return headers, data


def test_rejects_missing_or_wrong_key(server):
    _, base = server
    for url in ("/", "/?k=nope", "/stream.mjpg"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + url, timeout=5)
        assert e.value.code == 403


def test_page_and_mjpeg_frames(server):
    _, base = server
    html = urllib.request.urlopen(base + "/?k=abc", timeout=5).read().decode()
    assert "/stream.mjpg" in html and "REC" in html

    resp = urllib.request.urlopen(base + "/stream.mjpg?k=abc", timeout=5)
    assert resp.headers["Content-Type"].startswith("multipart/x-mixed-replace")
    seen = set()
    for _ in range(3):
        headers, data = _read_part(resp)
        assert headers[b"content-type"] == b"image/jpeg"
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (540, 960, 3)          # downscaled to max_width
        seen.add(int(img[0, 0, 0]))
    resp.close()
    assert len(seen) >= 2, "stream did not advance"


def test_commands_reach_the_live_loop(server):
    srv, base = server
    req = urllib.request.Request(base + "/cmd?c=rec&k=abc", method="POST")
    assert urllib.request.urlopen(req, timeout=5).status == 204
    assert srv.commands.get(timeout=1) == "rec"
    bad = urllib.request.Request(base + "/cmd?c=rm&k=abc", method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(bad, timeout=5)
    assert e.value.code == 400


# ------------------------------------------------------------ phone camera
def _jpeg(value, w=1280, h=720):
    img = np.full((h, w, 3), value, np.uint8)
    cv2.putText(img, str(value), (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _post(url, body=b"", headers=None):
    req = urllib.request.Request(url, data=body, method="POST", headers=headers or {})
    return urllib.request.urlopen(req, timeout=5)


@pytest.fixture
def phone():
    feed = PhoneFeed()
    srv = StreamServer(port=0, host="127.0.0.1", token="abc", phone=feed,
                       phone_cfg={"width": 1280, "height": 720, "fps": 30, "jpeg_quality": 0.6})
    yield feed, srv, f"http://127.0.0.1:{srv.port}"
    srv.close()


def _reader(feed, n, out):
    """Stand-in for the live loop: take n frames and answer each with its
    analysis (gives up after 10 s)."""
    deadline = time.monotonic() + 10
    while len(out) < n and time.monotonic() < deadline:
        ok, frame, t = feed.read(timeout=0.5)
        if ok:
            out.append((frame, t))
            feed.set_result(feed.current_id, json.dumps({"n": len(out), "v": int(frame[5, 5, 0])}).encode())


def test_page_has_camera_only_in_phone_mode(phone, server):
    _, _, base = phone
    html = urllib.request.urlopen(base + "/?k=abc", timeout=5).read().decode()
    cfg = json.loads(html.split("window.CFG = ", 1)[1].split(";</script>", 1)[0])
    assert cfg["width"] == 1280 and cfg["quality"] == 0.6 and cfg["upload_width"] == 1280
    assert '<script src="/app.js">' in html
    js = urllib.request.urlopen(base + "/app.js", timeout=5).read().decode()  # code only: no key needed
    assert "getUserMedia" in js
    _, viewer = server
    html = urllib.request.urlopen(viewer + "/?k=abc", timeout=5).read().decode()
    assert "stream.mjpg" in html and "window.CFG" not in html
    with pytest.raises(urllib.error.HTTPError) as e:  # viewer mode serves no app code
        urllib.request.urlopen(viewer + "/app.js", timeout=5)
    assert e.value.code in (403, 404)


def test_uploaded_frames_reach_the_live_loop(phone):
    feed, _, base = phone
    got = []
    th = threading.Thread(target=_reader, args=(feed, 3, got), daemon=True)
    th.start()
    for i, t in enumerate((100.0, 100.033, 100.066)):
        r = _post(f"{base}/frame?k=abc&s=one&t={t}", _jpeg(40 * (i + 1)), {"Content-Type": "image/jpeg"})
        assert r.status == 200 and r.headers["Content-Type"] == "application/json"
        ans = json.loads(r.read())  # the analysis of this very frame
        assert ans["n"] == i + 1 and abs(ans["v"] - 40 * (i + 1)) <= 3
    th.join(5)
    assert len(got) == 3
    assert got[0][0].shape == (720, 1280, 3)
    assert [abs(int(f[5, 5, 0]) - 40 * (i + 1)) <= 3 for i, (f, _) in enumerate(got)] == [True] * 3
    ts = [t for _, t in got]
    assert ts[0] == pytest.approx(0.0) and ts[1] - ts[0] == pytest.approx(0.033, abs=1e-6)
    assert feed.discontinuities == 0 and feed.size == (1280, 720)


def test_chunked_upload(phone):
    feed, _, base = phone
    data = _jpeg(90)
    got = []
    th = threading.Thread(target=_reader, args=(feed, 1, got), daemon=True)
    th.start()
    # an iterable body plus this header makes urllib send it as two chunks
    r = _post(f"{base}/frame?k=abc&s=x&t=1", [data[:1000], data[1000:]], {"Transfer-Encoding": "chunked"})
    th.join(5)
    assert r.status == 200 and got and abs(int(got[0][0][5, 5, 0]) - 90) <= 3


def test_frame_replaced_before_analysis_gets_no_answer(phone):
    """The PC was busy: a newer frame took the place of an older one. The older
    upload returns 204 at once (the phone interpolates), the newer is analysed."""
    feed, _, base = phone
    codes = {}

    def up(i):
        codes[i] = _post(f"{base}/frame?k=abc&s=z&t={i}", _jpeg(50 * (i + 1))).status

    a = threading.Thread(target=up, args=(0,))
    a.start()
    deadline = time.monotonic() + 5
    while feed.size is None and time.monotonic() < deadline:  # first frame is waiting
        time.sleep(0.01)
    b = threading.Thread(target=up, args=(1,))
    b.start()
    a.join(5)
    assert codes.get(0) == 204
    got = []
    _reader(feed, 1, got)
    b.join(5)
    assert codes.get(1) == 200 and abs(int(got[0][0][5, 5, 0]) - 100) <= 3


def test_gallery_crops_and_gps(phone):
    feed, srv, base = phone
    fixes = []
    srv.gallery = lambda: [{"id": 7, "title": "FIAT PANDA", "v": 3}]
    srv.crop = lambda gid: _jpeg(10) if gid == 7 else None
    srv.on_gps = fixes.append
    assert json.loads(urllib.request.urlopen(base + "/gallery.json?k=abc", timeout=5).read())[0]["id"] == 7
    r = urllib.request.urlopen(base + "/crop/7.jpg?k=abc&v=3", timeout=5)
    assert r.headers["Content-Type"] == "image/jpeg" and r.read()[:2] == bytes([0xFF, 0xD8])
    for url, code in ((base + "/crop/8.jpg?k=abc", 404), (base + "/crop/7.jpg?k=bad", 403),
                      (base + "/gallery.json", 403)):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url, timeout=5)
        assert e.value.code == code
    body = json.dumps({"lat": 45.1, "lon": 9.2, "acc": 6, "speed": None, "heading": 90}).encode()
    assert _post(base + "/gps?k=abc", body, {"Content-Type": "application/json"}).status == 204
    assert fixes == [{"lat": 45.1, "lon": 9.2, "acc": 6.0, "speed": None, "heading": 90.0}]
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(base + "/gps?k=abc", b'{"lat": "x"}')
    assert e.value.code == 400


def test_upload_rejections(phone, server):
    _, _, base = phone
    for url, body, code in ((f"{base}/frame?k=nope&t=1", _jpeg(1), 403),
                            (f"{base}/frame?k=abc&t=1", b"not a jpeg", 400)):
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(url, body)
        assert e.value.code == code
    _, viewer = server  # viewer-only server does not take frames
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(f"{viewer}/frame?k=abc&t=1", _jpeg(1))
    assert e.value.code == 404


def test_timeline_stays_increasing_across_reload_and_pause():
    feed = PhoneFeed()
    img = np.zeros((8, 8, 3), np.uint8)
    out = []

    def put(t, s):
        feed.put(img, t, s)
        out.append(feed.read(timeout=0)[2])

    put(500.0, "a")
    put(500.1, "a")
    put(3.0, "b")       # page reloaded: phone clock restarted
    assert feed.discontinuities == 1
    put(3.1, "b")
    put(33.1, "b")      # 30 s in background: no 30 s hole in the timeline
    assert feed.discontinuities == 2
    put(33.2, "b")
    assert all(b > a for a, b in zip(out, out[1:]))
    assert out[-1] - out[0] < 1.0
    assert out[3] - out[2] == pytest.approx(0.1) and out[5] - out[4] == pytest.approx(0.1)


# ------------------------------------------------------------------ bench
@pytest.fixture
def bench(tmp_path, monkeypatch):
    import aiview.webmodels as wm
    monkeypatch.setattr(wm, "WEB_MODELS", tmp_path)
    monkeypatch.setattr(wm, "ORT_DIR", tmp_path / "ort")
    (tmp_path / "ort").mkdir()
    (tmp_path / "ort" / "ort.webgpu.min.mjs").write_text("export const x = 1;")
    (tmp_path / "tiny.onnx").write_bytes(b"\x08\x01" * 1000)
    (tmp_path / "secret.txt").write_text("no")
    got = []
    srv = StreamServer(port=0, host="127.0.0.1", token="abc",
                       bench={"manifest": [{"id": "tiny", "kind": "yolo", "size": 320, "label": "T", "bytes": 2000}],
                              "on_result": got.append})
    yield srv, f"http://127.0.0.1:{srv.port}", got
    srv.close()


def test_bench_page_needs_key_and_is_isolated(bench):
    _, base, _ = bench
    for url in ("/bench", "/bench?k=nope", "/bench/manifest.json"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + url, timeout=5)
        assert e.value.code == 403
    with urllib.request.urlopen(base + "/bench?k=abc", timeout=5) as r:
        assert b"/bench.js" in r.read()
        assert r.headers["Cross-Origin-Embedder-Policy"] == "require-corp"
        assert r.headers["Cross-Origin-Opener-Policy"] == "same-origin"
    with urllib.request.urlopen(base + "/bench/manifest.json?k=abc", timeout=5) as r:
        assert [m["id"] for m in json.loads(r.read())["models"]] == ["tiny"]


def test_bench_files_are_public_but_whitelisted(bench):
    _, base, _ = bench
    with urllib.request.urlopen(base + "/bench.js", timeout=5) as r:
        assert b"onnxruntime" in r.read() and r.headers["Cross-Origin-Embedder-Policy"] == "require-corp"
    with urllib.request.urlopen(base + "/m/tiny.onnx", timeout=5) as r:
        assert r.read() == b"\x08\x01" * 1000
    with urllib.request.urlopen(base + "/ort/ort.webgpu.min.mjs", timeout=5) as r:
        assert r.headers["Content-Type"].startswith("text/javascript")
    for url in ("/m/other.onnx", "/m/../secret.txt", "/m/..%2Fsecret.onnx", "/ort/secret.txt", "/ort/../tiny.onnx"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + url, timeout=5)
        assert e.value.code in (403, 404)


def test_bench_results_reach_the_pc(bench):
    _, base, got = bench
    rep = {"device": {"webgpu": True}, "micro": [{"id": "tiny", "ep": "webgpu", "fps": 30.0}]}
    with _post(base + "/bench/result?k=abc", json.dumps(rep).encode(), {"Content-Type": "application/json"}) as r:
        assert r.status == 204
    assert got == [rep]
    for url, body, code in (("/bench/result", b"{}", 403), ("/bench/result?k=abc", b"nope", 400),
                            ("/bench/result?k=abc", b"[1]", 400)):
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(base + url, body)
        assert e.value.code == code
    assert len(got) == 1
