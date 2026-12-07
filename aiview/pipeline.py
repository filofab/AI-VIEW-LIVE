"""Per-frame processing shared by live and file modes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .detector import Detection, Detector
from .hud import Hud
from .labels import group
from .privacy import PrivacyFilter
from .scene import Scene
from .speed import SpeedConfig, SpeedEstimator, SpeedReading

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config.yaml"


def load_config(path=None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass
class FrameResult:
    image: np.ndarray
    detections: list[Detection]
    speed: SpeedReading | None
    regions: list = field(default_factory=list)  # blurred areas (x1, y1, x2, y2), pixels
    state: dict | None = None                     # scene description for the phone


EXCLUDE_FROM_SPEED = {"vehicle", "person", "animal"}  # things that move on their own


class Pipeline:
    def __init__(self, cfg: dict, blur: bool = True, recognize: bool | None = None,
                 weather: bool = False, cloud=None):
        self.cfg = cfg
        self.detector = Detector(cfg.get("detector", {}))
        self.privacy = PrivacyFilter(cfg.get("privacy", {}), enabled=blur)
        sp = cfg.get("speed", {}) or {}
        self.speed_enabled = bool(sp.get("enabled", True))
        self.speed = SpeedEstimator(SpeedConfig.from_dict(cfg.get("camera", {}), sp))
        self.hud = Hud(cfg.get("hud", {}))
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="speed")
        self._moving_boxes: list = []
        rcfg = cfg.get("recognition", {}) or {}
        if recognize is None:
            recognize = bool(rcfg.get("enabled", True))
        self.recognizer = None
        if recognize:
            from .attributes import Recognizer
            self.recognizer = Recognizer(rcfg)
        self.scene = Scene(self.speed, self.recognizer, cloud, rcfg,
                           gallery_size=int(rcfg.get("gallery_size", 50)))
        if weather:
            from .weather import Weather
            self.scene.weather = Weather(enabled=True)

    @property
    def privacy_state(self) -> str:
        if not self.privacy.enabled:
            return "OFF"
        return "ON" if self.privacy.plates_active else "FACES"

    @property
    def safe_to_save(self) -> bool:
        """True when plates and faces are both being blurred."""
        return self.privacy.enabled and self.privacy.plates_active

    def reset(self) -> None:
        self.detector.reset()
        self.privacy.reset()
        self.speed.reset()
        self.scene.reset()
        self._moving_boxes = []

    def warmup(self, width: int = 1280, height: int = 720, n: int = 3) -> None:
        """Run a few dummy frames so CUDA/DirectML initialisation does not
        freeze the first live frames."""
        dummy = np.zeros((height, width, 3), np.uint8)
        for i in range(n):
            self.process(dummy, i / 30.0)
        self.reset()

    def process(self, frame: np.ndarray, t_sec: float, fps: float | None = None,
                recording: bool = False, clock: str | None = None,
                render: bool = True, with_state: bool = False) -> FrameResult:
        self.privacy.submit(frame)          # plate model runs while YOLO runs
        speed_job = None
        if self.speed_enabled:              # optical flow (CPU) runs while YOLO (GPU) runs;
            speed_job = self._pool.submit(  # moving objects are masked with last frame's boxes
                self.speed.update, frame, t_sec, exclude_boxes=self._moving_boxes)
        dets = self.detector(frame)
        reading = speed_job.result() if speed_job is not None else None
        self._moving_boxes = [d.box for d in dets if group(d.name) in EXCLUDE_FROM_SPEED]
        regions = self.privacy.regions(frame, dets)
        out = frame.copy()
        self.privacy.apply(out, regions)
        self.scene.update(t_sec, frame, out, dets, self.privacy.plate_tracks,
                          video_kmh=reading.kmh if reading else None,
                          yaw_px=reading.yaw_px if reading else None)
        state = self.scene.state() if with_state else None
        if render:
            self.hud.draw(out, dets, reading, fps, recording, self.privacy_state, clock)
        return FrameResult(out, dets, reading, regions, state)

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        if self.recognizer is not None:
            self.recognizer.close()
        if self.scene.cloud is not None:
            self.scene.cloud.close()
