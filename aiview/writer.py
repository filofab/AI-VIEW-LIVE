"""MP4 output through an ffmpeg pipe (NVENC when available) with the original audio."""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np


def letterbox(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale to fit width x height keeping the aspect ratio, black bars around."""
    import cv2

    h, w = frame.shape[:2]
    s = min(width / w, height / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    out = np.zeros((height, width, 3), np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    out[y:y + nh, x:x + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def ffmpeg_path() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg non trovato nel PATH (installa con: winget install ffmpeg)")
    return exe


@lru_cache(maxsize=1)
def nvenc_works() -> bool:
    """Encode a few black frames with h264_nvenc to check the GPU encoder really works."""
    try:
        p = subprocess.run(
            [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
             "-i", "color=black:s=256x256:r=30:d=0.2", "-c:v", "h264_nvenc",
             "-f", "null", "-"],
            capture_output=True, timeout=20)
        return p.returncode == 0
    except (OSError, subprocess.TimeoutExpired, RuntimeError):
        return False


def _video_args(encoder: str, quality: int) -> list[str]:
    if encoder == "auto":
        encoder = "h264_nvenc" if nvenc_works() else "libx264"
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(quality),
                "-b:v", "0", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(quality),
            "-pix_fmt", "yuv420p"]


class FfmpegWriter:
    def __init__(self, path, width: int, height: int, fps: float,
                 audio_from=None, encoder: str = "auto", quality: int = 20):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = (width, height)
        cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", f"{fps:.6f}", "-i", "-"]
        if audio_from:
            cmd += ["-i", str(audio_from), "-map", "0:v:0", "-map", "1:a:0?",
                    "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += _video_args(encoder, quality)
        cmd += ["-movflags", "+faststart", str(self.path)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            raise ValueError(f"frame size {frame.shape[1]}x{frame.shape[0]} != {self.size}")
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError):
            self.close()
            raise

    def close(self) -> None:
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        try:
            proc.stdin.close()
        except OSError:
            pass
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg è uscito con codice {proc.returncode}:\n{err.strip()}")


class RealtimeRecorder:
    """Records a live stream at a constant frame rate: frames that arrive late
    are repeated and extra frames are dropped, so playback runs in real time."""

    def __init__(self, path, width: int, height: int, fps: float = 30.0,
                 encoder: str = "auto", quality: int = 22):
        self.fps = fps
        self.writer = FfmpegWriter(path, width, height, fps, encoder=encoder, quality=quality)
        self.path = self.writer.path
        self._t0 = None
        self._written = 0

    def write(self, frame: np.ndarray, t_sec: float) -> None:
        if self._t0 is None:
            self._t0 = t_sec
        if (frame.shape[1], frame.shape[0]) != self.writer.size:
            frame = letterbox(frame, *self.writer.size)  # e.g. the phone was rotated mid-recording
        due = int((t_sec - self._t0) * self.fps) + 1
        while self._written < due:
            self.writer.write(frame)
            self._written += 1

    def close(self) -> None:
        self.writer.close()
