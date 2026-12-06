"""Ego-speed estimation from a single forward-facing camera.

Assumes the road in front of the car is a flat plane. For a camera mounted at
height ``h`` (metres) with focal length ``f`` (pixels), a road point imaged at
row ``y`` below the horizon row ``y_h`` lies at forward distance

    Z = f * h / (y - y_h)

Road texture (asphalt grain, lane dashes, patches) is tracked frame to frame
with pyramidal Lucas-Kanade optical flow. Each tracked point gives a change in
distance dZ; the robust median of dZ / dt is the speed of the car.

Calibration that matters: horizon row (``horizon_frac``), camera height and
horizontal field of view. Any remaining constant error is absorbed by
``scale`` (tune it once against the speedometer).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class SpeedConfig:
    camera_height_m: float = 1.25
    hfov_deg: float = 68.0
    horizon_frac: float = 0.45   # horizon row as a fraction of frame height
    hood_frac: float = 0.90      # rows below this fraction (hood/dashboard) are ignored
    proc_width: int = 640        # frames are downscaled to this width for tracking
    min_dist_m: float = 4.0
    max_dist_m: float = 25.0
    lateral_half_width_m: float = 5.0  # width of the road strip that is tracked
    scale: float = 1.0           # final correction factor vs. the speedometer
    smoothing_tau_s: float = 0.6
    max_kmh: float = 250.0
    min_points: int = 12
    stale_after_s: float = 1.5   # show "--" if no valid measurement for this long

    @classmethod
    def from_dict(cls, camera: dict, speed: dict) -> "SpeedConfig":
        merged = {**(camera or {}), **(speed or {})}
        known = {k: v for k, v in merged.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class SpeedReading:
    kmh: float | None            # smoothed speed, None when unknown
    raw_kmh: float | None        # this frame's measurement before smoothing
    n_points: int                # inlier points used this frame
    debug_points: list = field(default_factory=list)  # (x, y) in original-frame pixels


class SpeedEstimator:
    def __init__(self, cfg: SpeedConfig):
        self.cfg = cfg
        self._prev_gray: np.ndarray | None = None
        self._prev_t: float | None = None
        self._smoothed: float | None = None   # m/s
        self._last_valid_t: float | None = None
        self._geom_key = None
        self._roi: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_t = None
        self._smoothed = None
        self._last_valid_t = None

    # ------------------------------------------------------------------ geometry
    def _geometry(self, proc_w: int, proc_h: int):
        c = self.cfg
        f = (proc_w / 2.0) / math.tan(math.radians(c.hfov_deg) / 2.0)
        y_h = c.horizon_frac * proc_h
        key = (proc_w, proc_h, f, y_h, c.hood_frac, c.min_dist_m, c.max_dist_m,
               c.lateral_half_width_m, c.camera_height_m)
        if key != self._geom_key:
            self._geom_key = key
            self._roi = self._build_roi(proc_w, proc_h, f, y_h)
        return f, y_h

    def _build_roi(self, w: int, h: int, f: float, y_h: float) -> np.ndarray:
        c = self.cfg
        y_far = y_h + f * c.camera_height_m / c.max_dist_m
        y_near = min(y_h + f * c.camera_height_m / c.min_dist_m, c.hood_frac * h)
        mask = np.zeros((h, w), np.uint8)
        if y_near <= y_far:
            return mask
        # Trapezoid with apex at the vanishing point: half-width in pixels at row y
        # is f * W / Z = (y - y_h) * W / h_cam.
        k = c.lateral_half_width_m / c.camera_height_m
        cx = w / 2.0
        pts = np.array([
            [cx - (y_far - y_h) * k, y_far],
            [cx + (y_far - y_h) * k, y_far],
            [cx + (y_near - y_h) * k, y_near],
            [cx - (y_near - y_h) * k, y_near],
        ], np.float32)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
        return mask

    # ------------------------------------------------------------------- update
    def update(self, frame_bgr: np.ndarray, t_sec: float,
               exclude_boxes=None) -> SpeedReading:
        """Feed one frame. ``exclude_boxes`` are (x1, y1, x2, y2) in frame pixels
        (moving vehicles/people) whose texture must not be used."""
        c = self.cfg
        H, W = frame_bgr.shape[:2]
        s = c.proc_width / float(W)
        pw, ph = c.proc_width, max(1, int(round(H * s)))
        small = cv2.resize(frame_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        f, y_h = self._geometry(pw, ph)

        prev_gray, prev_t = self._prev_gray, self._prev_t
        self._prev_gray, self._prev_t = gray, t_sec

        raw_ms = None
        n_in = 0
        dbg: list = []
        if prev_gray is not None and prev_gray.shape == gray.shape and t_sec > prev_t:
            dt = t_sec - prev_t
            mask = self._roi.copy()
            if exclude_boxes:
                pad = 6
                for (x1, y1, x2, y2) in exclude_boxes:
                    cv2.rectangle(mask,
                                  (int(x1 * s) - pad, int(y1 * s) - pad),
                                  (int(x2 * s) + pad, int(y2 * s) + pad), 0, -1)
            raw_ms, n_in, dbg = self._measure(prev_gray, gray, mask, f, y_h, dt)
            dbg = [(x / s, y / s) for (x, y) in dbg]

        if raw_ms is not None:
            raw_ms = max(0.0, raw_ms * c.scale)
            if raw_ms * 3.6 <= c.max_kmh:
                dt = (t_sec - prev_t) if prev_t is not None else 0.0
                if self._smoothed is None:
                    self._smoothed = raw_ms
                else:
                    a = 1.0 - math.exp(-dt / max(c.smoothing_tau_s, 1e-3))
                    self._smoothed += a * (raw_ms - self._smoothed)
                self._last_valid_t = t_sec
            else:
                raw_ms = None

        if self._last_valid_t is None or t_sec - self._last_valid_t > c.stale_after_s:
            kmh = None
            if self._last_valid_t is not None:
                self._smoothed = None
        else:
            kmh = self._smoothed * 3.6 if self._smoothed is not None else None

        return SpeedReading(kmh=kmh,
                            raw_kmh=raw_ms * 3.6 if raw_ms is not None else None,
                            n_points=n_in, debug_points=dbg)

    def _measure(self, g0, g1, mask, f, y_h, dt):
        c = self.cfg
        p0 = cv2.goodFeaturesToTrack(g0, maxCorners=160, qualityLevel=0.003,
                                     minDistance=8, mask=mask, blockSize=5)
        if p0 is None or len(p0) < c.min_points:
            return None, 0, []
        lk = dict(winSize=(21, 21), maxLevel=4,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
        fb_err = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 0.8)
        a = p0.reshape(-1, 2)[ok]
        b = p1.reshape(-1, 2)[ok]
        if len(a) < c.min_points:
            return None, 0, []

        da = a[:, 1] - y_h
        db = b[:, 1] - y_h
        valid = (da > 1.0) & (db > 1.0)
        a, b, da, db = a[valid], b[valid], da[valid], db[valid]
        if len(a) < c.min_points:
            return None, 0, []

        hcam = c.camera_height_m
        z0 = f * hcam / da
        z1 = f * hcam / db
        v = (z0 - z1) / dt                     # m/s, positive when driving forward

        med = np.median(v)
        mad = np.median(np.abs(v - med)) * 1.4826
        tol = max(3.0 * mad, 0.3)              # 0.3 m/s floor so a still scene is not over-filtered
        inl = np.abs(v - med) <= tol
        if inl.sum() < c.min_points:
            return None, int(inl.sum()), []
        est = float(np.median(v[inl]))
        return est, int(inl.sum()), [tuple(p) for p in b[inl]]
