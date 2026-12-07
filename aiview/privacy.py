"""Privacy: blur licence plates and faces before anything is shown or saved.

Plates come from open-image-models' ONNX licence-plate detector. Each plate is
attached to the tracked vehicle it sits on, so if the detector misses it for a
few frames the blur follows the vehicle instead of flickering off.
Faces are covered by blurring the head zone (top part) of every person box,
which also works for small, far-away pedestrians.
"""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor

import cv2
import numpy as np

from .detector import VEHICLES, Detection

log = logging.getLogger(__name__)


class PlateModelError(RuntimeError):
    pass


def _ort_providers() -> list[str]:
    import onnxruntime as ort
    avail = ort.get_available_providers()
    order = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    return [p for p in order if p in avail] or avail


class PlateDetector:
    def __init__(self, model_name: str, conf: float):
        try:
            from open_image_models import create_detector
        except Exception as e:  # noqa: BLE001
            raise PlateModelError(f"open-image-models non disponibile: {e}") from e
        try:
            self._det = create_detector(model_name, conf_thresh=conf, providers=_ort_providers())
        except Exception as e:  # noqa: BLE001
            raise PlateModelError(f"modello targhe '{model_name}' non caricato: {e}") from e

    def __call__(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        out = []
        for d in self._det.predict(frame):
            bb = d.bounding_box
            out.append((float(bb.x1), float(bb.y1), float(bb.x2), float(bb.y2)))
        return out


def _expand(box, fx: float, fy: float, w: int, h: int):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * fx, (y2 - y1) * fy
    return (max(0, int(x1 - dx)), max(0, int(y1 - dy)),
            min(w, int(x2 + dx)), min(h, int(y2 + dy)))


class PrivacyFilter:
    def __init__(self, cfg: dict, enabled: bool = True):
        self.cfg = cfg
        self.enabled = enabled
        self.faces = enabled and bool(cfg.get("faces", True))
        self.head_frac = float(cfg.get("head_frac", 0.22))
        self.style = cfg.get("style", "blur")
        self.every_n = max(1, int(cfg.get("plate_every_n", 1)))
        self.hold = int(cfg.get("plate_hold_frames", 10))
        self.plates_error: str | None = None
        self._plates = None
        if enabled and cfg.get("plates", True):
            try:
                self._plates = PlateDetector(cfg.get("plate_model", "yolo-v9-s-608-license-plate-end2end"),
                                             float(cfg.get("plate_conf", 0.25)))
            except PlateModelError as e:
                self.plates_error = str(e)
                log.warning("Sfocatura targhe NON attiva: %s", e)
        self._frame_idx = 0
        # track_id -> (list of plate boxes relative to the vehicle box, frames left)
        self._by_vehicle: dict[int, tuple[list, int]] = {}
        # plates not attached to a tracked vehicle: (abs box, frames left)
        self._loose: list[tuple[tuple, int]] = []
        self.plate_tracks: set[int] = set()  # vehicles whose plate is being blurred this frame
        # the plate model runs in a worker thread, in parallel with YOLO
        self._pool = ThreadPoolExecutor(max_workers=1) if self._plates is not None else None
        self._future: Future | None = None

    @property
    def plates_active(self) -> bool:
        return self._plates is not None

    def reset(self) -> None:
        if self._future is not None:
            self._future.result()
            self._future = None
        self._frame_idx = 0
        self._by_vehicle.clear()
        self._loose.clear()
        self.plate_tracks = set()

    def _is_plate_frame(self) -> bool:
        return self._frame_idx % self.every_n == 0

    def submit(self, frame: np.ndarray) -> None:
        """Start plate detection for this frame in the background. Call before
        running the object detector, then call regions() with the same frame.
        The frame must not be modified until regions() returns."""
        if self.enabled and self._plates is not None and self._is_plate_frame():
            self._future = self._pool.submit(self._plates, frame)

    # ----------------------------------------------------------------- regions
    def regions(self, frame: np.ndarray, dets: list[Detection]) -> list[tuple[int, int, int, int]]:
        if not self.enabled:
            return []
        h, w = frame.shape[:2]
        out = []
        if self.faces:
            for d in dets:
                if d.name == "person":
                    bw, bh = d.x2 - d.x1, d.y2 - d.y1
                    # Full-body boxes: head ~ top fifth. Boxes cut by the frame edge
                    # (close-ups) are wide and short: there the head scales with width.
                    head_h = min(bh, max(bh * self.head_frac, bw * 0.75))
                    out.append(_expand((d.x1, d.y1, d.x2, d.y1 + head_h), 0.08, 0.10, w, h))
        if self._plates is not None:
            out += self._plate_regions(frame, dets, w, h)
        self._frame_idx += 1
        return out

    def _plate_regions(self, frame, dets, w, h):
        vehicles = {d.track_id: d for d in dets if d.name in VEHICLES and d.track_id is not None}
        if self._is_plate_frame():
            if self._future is not None:
                plates, self._future = self._future.result(), None
            else:
                plates = self._plates(frame)
            fresh: dict[int, list] = {}
            loose = []
            for pb in plates:
                cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
                owner = None
                for tid, v in vehicles.items():
                    if v.x1 <= cx <= v.x2 and v.y1 <= cy <= v.y2:
                        if owner is None or _area(v) < _area(vehicles[owner]):
                            owner = tid
                if owner is None:
                    loose.append((pb, self.hold // 2))
                else:
                    v = vehicles[owner]
                    vw, vh = max(v.x2 - v.x1, 1), max(v.y2 - v.y1, 1)
                    rel = ((pb[0] - v.x1) / vw, (pb[1] - v.y1) / vh,
                           (pb[2] - v.x1) / vw, (pb[3] - v.y1) / vh)
                    fresh.setdefault(owner, []).append(rel)
            # age old entries, then overwrite with fresh ones
            self._by_vehicle = {k: (r, n - 1) for k, (r, n) in self._by_vehicle.items() if n > 1}
            for k, rels in fresh.items():
                self._by_vehicle[k] = (rels, self.hold)
            # keep older loose plates only where nothing fresh overlaps them
            kept = [(b, n - 1) for b, n in self._loose
                    if n > 1 and all(_iou(b, f) < 0.2 for f, _ in loose)]
            self._loose = kept + loose
        else:
            self._by_vehicle = {k: (r, n - 1) for k, (r, n) in self._by_vehicle.items() if n > 1}
            self._loose = [(b, n - 1) for b, n in self._loose if n > 1]

        out = []
        self.plate_tracks = set()
        for tid, (rels, _) in self._by_vehicle.items():
            v = vehicles.get(tid)
            if v is None:
                continue
            self.plate_tracks.add(tid)
            vw, vh = v.x2 - v.x1, v.y2 - v.y1
            for rx1, ry1, rx2, ry2 in rels:
                box = (v.x1 + rx1 * vw, v.y1 + ry1 * vh, v.x1 + rx2 * vw, v.y1 + ry2 * vh)
                out.append(_expand(box, 0.15, 0.25, w, h))
        for b, _ in self._loose:
            out.append(_expand(b, 0.15, 0.25, w, h))
        return out

    # ------------------------------------------------------------------- apply
    def apply(self, frame: np.ndarray, regions) -> None:
        for x1, y1, x2, y2 in regions:
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            roi = frame[y1:y2, x1:x2]
            if self.style == "pixelate":
                bw = max(1, (x2 - x1) // 10)
                bh = max(1, (y2 - y1) // 10)
                small = cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_AREA)
                frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1),
                                                 interpolation=cv2.INTER_NEAREST)
            else:
                # Downscale -> blur -> upscale: strong, smooth and ~20x faster than
                # a full-resolution Gaussian with a huge kernel.
                rw, rh = x2 - x1, y2 - y1
                small = cv2.resize(roi, (max(2, rw // 10), max(2, rh // 10)),
                                   interpolation=cv2.INTER_AREA)
                small = cv2.GaussianBlur(small, (0, 0), 1.2)
                frame[y1:y2, x1:x2] = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)


def _area(d: Detection) -> float:
    return (d.x2 - d.x1) * (d.y2 - d.y1)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
