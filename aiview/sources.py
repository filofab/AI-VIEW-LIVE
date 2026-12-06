"""Video inputs: webcam index (incl. iPhone via Camo/DroidCam), file, or stream URL."""

from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # no warnings for empty camera indexes

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def _is_index(spec) -> bool:
    return isinstance(spec, int) or (isinstance(spec, str) and spec.strip().isdigit())


class FrameSource:
    """Uniform reader. ``read()`` returns (ok, frame_bgr, t_sec).

    For files, t_sec is the frame's own timestamp (handles variable frame rate
    phone clips). For cameras and streams it is wall-clock time since opening.
    """

    def __init__(self, spec, width: int | None = None, height: int | None = None,
                 fps: float | None = None):
        self.spec = spec
        self.is_file = False
        if _is_index(spec):
            idx = int(spec)
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(idx, backend)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(idx)
            if width and height:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps:
                self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif Path(str(spec)).exists():
            self.is_file = True
            self.cap = cv2.VideoCapture(str(spec))
        else:  # rtsp://, http://...
            self.cap = cv2.VideoCapture(str(spec), cv2.CAP_FFMPEG)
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


def dshow_device_names() -> list[str]:
    """Video device names in DirectShow order (same order as OpenCV indices
    with CAP_DSHOW). Uses ffmpeg; returns [] if unavailable."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or sys.platform != "win32":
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


def list_cameras(max_index: int = 6) -> list[dict]:
    names = dshow_device_names()
    found = []
    for i in range(max_index):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(i, backend)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        info = {
            "index": i,
            "name": names[i] if i < len(names) else "?",
            "ok": bool(ok),
            "width": frame.shape[1] if ok else int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": frame.shape[0] if ok else int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
        }
        cap.release()
        found.append(info)
    return found


def expand_inputs(path: str) -> list[Path]:
    p = Path(path)
    if p.is_dir():
        return sorted(q for q in p.iterdir() if q.suffix.lower() in VIDEO_EXTS)
    return [p]
