"""Synthetic check of the ground-plane speed estimator.

A textured road (top-down image) is rendered in perspective for a camera at a
known height, field of view and horizon, moving forward at a known speed. The
estimator must recover that speed.
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aiview.speed import SpeedConfig, SpeedEstimator  # noqa: E402

W, H = 1280, 720
SS = 2                      # supersampling factor for rendering
HCAM = 1.3
HFOV = 68.0
HORIZON_FRAC = 0.42
M_PER_PX = 0.02             # texture resolution
TEX_W_M, TEX_L_M = 24.0, 260.0
FPS = 30.0


def _road_texture(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tw, tl = int(TEX_W_M / M_PER_PX), int(TEX_L_M / M_PER_PX)
    tex = np.zeros((tl, tw), np.float32)
    # Multi-scale grain, like asphalt plus larger patches.
    for sigma, amp in ((1.5, 40), (6, 35), (20, 30)):
        n = rng.standard_normal((tl, tw)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), sigma)
        n /= n.std() + 1e-6
        tex += amp * n
    tex += 110
    # Dashed lane lines: 3 m dash, 6 m gap, 0.15 m wide, at +-1.75 m.
    for xm in (-1.75, 1.75):
        x0 = int((xm + TEX_W_M / 2) / M_PER_PX)
        for z in np.arange(0, TEX_L_M, 9.0):
            cv2.rectangle(tex, (x0 - 4, int(z / M_PER_PX)),
                          (x0 + 4, int((z + 3.0) / M_PER_PX)), 235, -1)
    tex = np.clip(tex, 0, 255).astype(np.uint8)
    return cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)


def _render(tex: np.ndarray, z_cam: float) -> np.ndarray:
    w, h = W * SS, H * SS
    f = (w / 2) / math.tan(math.radians(HFOV) / 2)
    cx, yh = w / 2, HORIZON_FRAC * h
    # image ~ [[f, cx, 0], [0, yh, f*h], [0, 1, 0]] @ (X, Z, 1)
    h1 = np.array([[f, cx, 0], [0, yh, f * HCAM], [0, 1, 0]], np.float64)
    # (X, Z, 1) from texture pixel (u, v): X = u*m - W/2, Z = v*m - z_cam
    t = np.array([[M_PER_PX, 0, -TEX_W_M / 2],
                  [0, M_PER_PX, -z_cam],
                  [0, 0, 1]], np.float64)
    img = cv2.warpPerspective(tex, h1 @ t, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(200, 170, 140))
    img[: int(yh) + 1] = (200, 170, 140)   # sky (the warp mirrors ground there)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def _run(speed_kmh: float, n_frames: int = 45) -> list:
    tex = _road_texture()
    est = SpeedEstimator(SpeedConfig(camera_height_m=HCAM, hfov_deg=HFOV,
                                     horizon_frac=HORIZON_FRAC, hood_frac=1.0))
    v = speed_kmh / 3.6
    out = []
    for i in range(n_frames):
        t = i / FPS
        frame = _render(tex, z_cam=1.0 + v * t)
        out.append(est.update(frame, t))
    return out


@pytest.mark.parametrize("kmh", [30.0, 50.0, 90.0])
def test_recovers_forward_speed(kmh):
    readings = _run(kmh)
    tail = [r.kmh for r in readings[15:]]
    assert all(x is not None for x in tail), "estimator lost track"
    mean = float(np.mean(tail))
    assert abs(mean - kmh) / kmh < 0.05, f"expected ~{kmh} km/h, got {mean:.1f}"


def test_stationary_is_zero():
    readings = _run(0.0, n_frames=20)
    tail = [r.kmh for r in readings[5:]]
    assert all(x is not None for x in tail)
    assert max(tail) < 1.0


def test_excluded_boxes_remove_points():
    tex = _road_texture()
    est = SpeedEstimator(SpeedConfig(camera_height_m=HCAM, hfov_deg=HFOV,
                                     horizon_frac=HORIZON_FRAC, hood_frac=1.0))
    est.update(_render(tex, 1.0), 0.0)
    r = est.update(_render(tex, 1.5), 1 / FPS, exclude_boxes=[(0, 0, W, H)])
    assert r.raw_kmh is None and r.n_points == 0
