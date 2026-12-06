"""Per-frame processing shared by live and file modes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .detector import MOVABLE, Detection, Detector
from .hud import Hud
from .privacy import PrivacyFilter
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


class Pipeline:
    def __init__(self, cfg: dict, blur: bool = True):
        self.cfg = cfg
        self.detector = Detector(cfg.get("detector", {}))
        self.privacy = PrivacyFilter(cfg.get("privacy", {}), enabled=blur)
        sp = cfg.get("speed", {}) or {}
        self.speed_enabled = bool(sp.get("enabled", True))
        self.speed = SpeedEstimator(SpeedConfig.from_dict(cfg.get("camera", {}), sp))
        self.hud = Hud(cfg.get("hud", {}))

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

    def warmup(self, width: int = 1280, height: int = 720, n: int = 3) -> None:
        """Run a few dummy frames so CUDA/DirectML initialisation does not
        freeze the first live frames."""
        dummy = np.zeros((height, width, 3), np.uint8)
        for i in range(n):
            self.process(dummy, i / 30.0)
        self.reset()

    def process(self, frame: np.ndarray, t_sec: float, fps: float | None = None,
                recording: bool = False, clock: str | None = None) -> FrameResult:
        self.privacy.submit(frame)          # plate model runs while YOLO runs
        dets = self.detector(frame)
        reading = None
        if self.speed_enabled:
            reading = self.speed.update(frame, t_sec,
                                        exclude_boxes=[d.box for d in dets if d.name in MOVABLE])
        regions = self.privacy.regions(frame, dets)
        out = frame.copy()
        self.privacy.apply(out, regions)
        self.hud.draw(out, dets, reading, fps, recording, self.privacy_state, clock)
        return FrameResult(out, dets, reading)
