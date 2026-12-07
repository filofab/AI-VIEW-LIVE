"""Object detection + multi-object tracking (Ultralytics YOLO + ByteTrack)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}
MOVABLE = VEHICLES | {"person"}


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    name: str
    conf: float
    track_id: int | None = None

    @property
    def box(self):
        return (self.x1, self.y1, self.x2, self.y2)


class Detector:
    def __init__(self, cfg: dict):
        import torch
        from ultralytics import YOLO

        self.model = YOLO(cfg.get("model", "yolo11s.pt"))
        dev = str(cfg.get("device", "auto"))
        if dev == "auto":
            dev = "0" if torch.cuda.is_available() else "cpu"
        self.device = dev
        self.half = bool(cfg.get("half", True)) and dev != "cpu"
        self.imgsz = int(cfg.get("imgsz", 640))
        self.conf = float(cfg.get("conf", 0.35))
        self.tracker = cfg.get("tracker", "bytetrack.yaml")

        names = self.model.names  # {id: name}
        wanted = cfg.get("classes")
        if not wanted or wanted == "all":
            wanted = list(names.values())
        by_name = {v: k for k, v in names.items()}
        missing = [c for c in wanted if c not in by_name]
        if missing:
            raise ValueError(f"Classi non presenti nel modello: {missing}")
        self.class_ids = [by_name[c] for c in wanted]
        self.names = names

    def reset(self) -> None:
        """Forget track IDs (call between different videos)."""
        pred = getattr(self.model, "predictor", None)
        for t in getattr(pred, "trackers", None) or []:
            t.reset()

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.track(frame, persist=True, classes=self.class_ids,
                               conf=self.conf, imgsz=self.imgsz, device=self.device,
                               quantize="fp16" if self.half else None,
                               tracker=self.tracker, verbose=False)[0]
        b = res.boxes
        if b is None or len(b) == 0:
            return []
        xyxy = b.xyxy.cpu().numpy()
        cls = b.cls.cpu().numpy().astype(int)
        conf = b.conf.cpu().numpy()
        ids = b.id.cpu().numpy().astype(int) if b.id is not None else [None] * len(xyxy)
        return [Detection(float(x1), float(y1), float(x2), float(y2), self.names[c],
                          float(p), int(i) if i is not None else None)
                for (x1, y1, x2, y2), c, p, i in zip(xyxy, cls, conf, ids)]
