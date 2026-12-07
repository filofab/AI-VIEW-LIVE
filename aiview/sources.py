"""Video inputs: camera (incl. iPhone via DroidCam/Camo), file, or stream URL.

Camera sources (as printed by ``aiview.py cameras``):
  "1"          DirectShow index 1 on Windows (any backend elsewhere)
  "msmf:1"     Media Foundation index 1. Some virtual cameras (e.g. DroidCam)
               only work through Media Foundation.
  "dshow:1"    DirectShow index 1, explicitly
  "droidcam"   first working camera whose name contains this text
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # no warnings for empty camera indexes
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # much faster MSMF open

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
IS_WIN = sys.platform == "win32"
BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}


def parse_camera_spec(spec) -> tuple[str, int] | None:
    s = str(spec).strip().lower()
    m = re.fullmatch(r"(dshow|msmf|any):(\d+)", s)
    if m:
        return m.group(1), int(m.group(2))
    if s.isdigit():
        return ("dshow" if IS_WIN else "any"), int(s)
    return None


def _open_camera(backend: str, idx: int, width=None, height=None, fps=None):
    cap = cv2.VideoCapture(idx, BACKENDS[backend])
    if not cap.isOpened():
        cap.release()
        return None
    if width and height:
        if backend == "dshow":
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps:
        cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class FrameSource:
    """Uniform reader. ``read()`` returns (ok, frame_bgr, t_sec).

    For files, t_sec is the frame's own timestamp (handles variable frame rate
    phone clips). For cameras and streams it is wall-clock time since opening.
    """

    def __init__(self, spec, width: int | None = None, height: int | None = None,
                 fps: float | None = None):
        self.spec = spec
        self.is_file = False
        self.label = str(spec)
        s = str(spec)
        cam = parse_camera_spec(spec)
        if cam is None and not Path(s).exists() and "://" not in s:
            cam = find_camera_by_name(s)

        if cam is not None:
            backend, idx = cam
            self.cap = _open_camera(backend, idx, width, height, fps)
            if self.cap is None:
                raise RuntimeError(
                    f"Impossibile aprire la telecamera {backend}:{idx}. "
                    "Esegui 'python aiview.py cameras' per vedere le sorgenti che funzionano "
                    "(DroidCam di solito è msmf:N).")
            self.label = f"{backend}:{idx}"
        elif Path(s).exists():
            self.is_file = True
            self.cap = cv2.VideoCapture(s)
        else:  # rtsp://, http://...
            self.cap = cv2.VideoCapture(s, cv2.CAP_FFMPEG)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Impossibile aprire la sorgente video: {spec}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not (1.0 <= self.fps <= 240.0):
            self.fps = 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if self.is_file else 0
        self._t0 = time.perf_counter()
        self._idx = 0
        self._last_t = -1.0

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None, 0.0
        if self.is_file:
            t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t <= self._last_t or (t == 0.0 and self._idx > 0):
                t = self._idx / self.fps
            self._last_t = t
        else:
            t = time.perf_counter() - self._t0
        self._idx += 1
        return True, frame, t

    def release(self):
        self.cap.release()


# ------------------------------------------------------------------ discovery
def dshow_device_names() -> list[str]:
    """Video device names in DirectShow order (same order as OpenCV indices
    with CAP_DSHOW). Uses ffmpeg; returns [] if unavailable."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not IS_WIN:
        return []
    try:
        p = subprocess.run([ffmpeg, "-hide_banner", "-list_devices", "true",
                            "-f", "dshow", "-i", "dummy"],
                           capture_output=True, text=True, timeout=15,
                           encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return []
    names = []
    for line in p.stderr.splitlines():
        m = re.search(r'"([^"]+)"\s+\(video\)', line)
        if m:
            names.append(m.group(1))
    return names


def _probe(backend: str, idx: int):
    """Open a camera briefly. Returns (width, height, signature) or None.
    The signature is an 8x6 colour thumbnail used only to tell devices apart."""
    cap = _open_camera(backend, idx)
    if cap is None:
        return None
    frame = None
    for _ in range(6):  # first frames can be black while exposure settles
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
    cap.release()
    if frame is None:
        return None
    # Normalised (zero mean, unit contrast) so different auto-exposure between
    # two opens of the same camera does not matter, only the scene layout.
    sig = cv2.resize(frame, (8, 6), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    sig = (sig - sig.mean()) / (sig.std() + 1e-6)
    return frame.shape[1], frame.shape[0], sig


def list_cameras(max_index: int = 6) -> list[dict]:
    """Working cameras with the exact ``--source`` value to use for each."""
    if not IS_WIN:
        out = []
        for i in range(max_index):
            p = _probe("any", i)
            if p:
                out.append({"source": str(i), "backend": "any", "index": i,
                            "name": "?", "ok": True, "width": p[0], "height": p[1]})
        return out

    names = dshow_device_names()
    dshow, sigs = [], {}
    for i in range(max(len(names), max_index)):
        name = names[i] if i < len(names) else "?"
        p = _probe("dshow", i)
        if p is None:
            if i < len(names):
                dshow.append({"source": str(i), "backend": "dshow", "index": i,
                              "name": name, "ok": False, "width": 0, "height": 0})
            continue
        sigs[i] = p[2]
        dshow.append({"source": str(i), "backend": "dshow", "index": i,
                      "name": name, "ok": True, "width": p[0], "height": p[1]})

    msmf = []
    for i in range(max_index):
        p = _probe("msmf", i)
        if p is None:
            continue
        # Same physical device as a working DirectShow entry? Compare thumbnails.
        dist = {j: float(np.abs(s - p[2]).mean()) for j, s in sigs.items()}
        same = sorted((j for j, dd in dist.items() if dd < 0.35), key=dist.get)
        msmf.append({"source": f"msmf:{i}", "backend": "msmf", "index": i, "name": None,
                     "ok": True, "width": p[0], "height": p[1], "dup_of": same[0] if same else None})

    # Name the Media Foundation devices that only work there: if exactly one
    # DirectShow device failed and exactly one MSMF device is unmatched, they are the same.
    failed = [d for d in dshow if not d["ok"] and not _is_known_dshow_only(d["name"])]
    unmatched = [m for m in msmf if m["dup_of"] is None]
    if len(failed) == 1 and len(unmatched) == 1:
        unmatched[0]["name"] = failed[0]["name"]
        failed[0]["msmf"] = unmatched[0]["source"]
    for m in msmf:
        if m["dup_of"] is not None:
            m["name"] = next(d["name"] for d in dshow if d["index"] == m["dup_of"])
        elif m["name"] is None:
            m["name"] = "? (Media Foundation)"

    out = [d for d in dshow if d["ok"]]
    out += [m for m in msmf if m["dup_of"] is None]
    out += [d for d in dshow if not d["ok"] and "msmf" not in d
            and not _is_known_dshow_only(d["name"])]
    return out


def _is_known_dshow_only(name: str) -> bool:
    """Virtual devices that never deliver frames unless their app is streaming."""
    return bool(re.search(r"meta quest|oculus", name, re.I))


def find_camera_by_name(text: str) -> tuple[str, int]:
    cams = list_cameras()
    for c in cams:
        if c["ok"] and text.lower() in (c["name"] or "").lower():
            return c["backend"], c["index"]
    avail = ", ".join(f"{c['source']}={c['name']}" for c in cams if c["ok"]) or "nessuna"
    raise RuntimeError(f"Nessuna telecamera funzionante con nome '{text}'. Disponibili: {avail}")


def expand_inputs(path: str) -> list[Path]:
    p = Path(path)
    if p.is_dir():
        return sorted(q for q in p.iterdir() if q.suffix.lower() in VIDEO_EXTS)
    return [p]
