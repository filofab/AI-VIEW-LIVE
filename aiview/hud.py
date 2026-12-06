"""Overlay drawing: corner-bracket boxes, labels, reticle, data panel."""

from __future__ import annotations

import time
from collections import Counter

import cv2
import numpy as np

from .detector import Detection
from .speed import SpeedReading

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_B = cv2.FONT_HERSHEY_DUPLEX
AA = cv2.LINE_AA

DEFAULT_COLORS = {  # BGR
    "car": (255, 200, 0), "truck": (255, 140, 40), "bus": (255, 90, 90),
    "motorcycle": (0, 220, 255), "bicycle": (0, 255, 170), "person": (60, 80, 255),
    "traffic light": (80, 255, 80), "stop sign": (40, 40, 255),
}
DEFAULT_SHORT = {
    "car": "CAR", "truck": "TRUCK", "bus": "BUS", "motorcycle": "MOTO",
    "bicycle": "BIKE", "person": "PED", "traffic light": "LIGHT", "stop sign": "STOP",
}
ACCENT = (255, 230, 120)
TEXT = (235, 245, 245)


class Hud:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.visible = True
        self.title = cfg.get("title", "AI VIEW // LIVE")
        self.colors = {**DEFAULT_COLORS, **{k: tuple(v) for k, v in (cfg.get("colors") or {}).items()}}
        self.short = {**DEFAULT_SHORT, **(cfg.get("short_names") or {})}
        self.show_reticle = bool(cfg.get("show_reticle", True))
        self.show_points = bool(cfg.get("show_speed_points", False))
        self.panel_alpha = float(cfg.get("panel_alpha", 0.55))

    def draw(self, img: np.ndarray, dets: list[Detection], speed: SpeedReading | None,
             fps: float | None, recording: bool, privacy: str, clock: str | None = None) -> None:
        h, w = img.shape[:2]
        s = h / 720.0
        overlay = img.copy()

        for d in dets:
            self._box(img, overlay, d, s)
        if self.visible:
            self._panel(img, overlay, dets, speed, fps, recording, privacy, clock, s)
        cv2.addWeighted(overlay, self.panel_alpha, img, 1 - self.panel_alpha, 0, dst=img)

        # crisp elements on top of the blended layer
        for d in dets:
            self._brackets(img, d, s)
            self._label(img, d, s)
        if self.visible:
            self._panel_text(img, dets, speed, fps, recording, privacy, clock, s)
            if self.show_reticle:
                self._reticle(img, s)
            if self.show_points and speed is not None:
                for x, y in speed.debug_points:
                    cv2.circle(img, (int(x), int(y)), max(1, int(2 * s)), (0, 255, 0), -1, AA)

    # ------------------------------------------------------------------ boxes
    def _color(self, d: Detection):
        return self.colors.get(d.name, ACCENT)

    def _box(self, img, overlay, d, s):
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), self._color(d), max(1, int(1 * s)), AA)

    def _brackets(self, img, d, s):
        x1, y1, x2, y2 = map(int, d.box)
        c = self._color(d)
        t = max(2, int(2 * s))
        L = int(max(6, min(x2 - x1, y2 - y1) * 0.22))
        for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(img, (px, py), (px + dx * L, py), c, t, AA)
            cv2.line(img, (px, py), (px, py + dy * L), c, t, AA)

    def _label(self, img, d, s):
        x1, y1 = int(d.x1), int(d.y1)
        tid = f" #{d.track_id}" if d.track_id is not None else ""
        txt = f"{self.short.get(d.name, d.name.upper())}{tid}  {int(d.conf * 100)}%"
        fs = 0.45 * s
        th = max(1, int(1 * s))
        (tw, tht), base = cv2.getTextSize(txt, FONT, fs, th)
        pad = int(4 * s)
        top = y1 - tht - 2 * pad
        if top < 0:
            top = y1 + int(2 * s)
        x1 = max(0, min(x1, img.shape[1] - tw - 2 * pad - int(2 * s)))
        c = self._color(d)
        cv2.rectangle(img, (x1, top), (x1 + tw + 2 * pad, top + tht + 2 * pad), (20, 20, 20), -1)
        cv2.rectangle(img, (x1, top), (x1 + int(3 * s), top + tht + 2 * pad), c, -1)
        cv2.putText(img, txt, (x1 + pad + int(2 * s), top + tht + pad), FONT, fs, TEXT, th, AA)

    # ---------------------------------------------------------------- reticle
    def _reticle(self, img, s):
        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2
        r = int(18 * s)
        t = max(1, int(1 * s))
        cv2.circle(img, (cx, cy), r, ACCENT, t, AA)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cv2.line(img, (cx + dx * (r + int(4 * s)), cy + dy * (r + int(4 * s))),
                     (cx + dx * (r + int(14 * s)), cy + dy * (r + int(14 * s))), ACCENT, t, AA)
        cv2.circle(img, (cx, cy), max(1, int(2 * s)), ACCENT, -1, AA)

    # ------------------------------------------------------------------ panel
    def _panel_rect(self, img, s):
        h, w = img.shape[:2]
        pw, ph = int(290 * s), int(190 * s)
        m = int(16 * s)
        return w - pw - m, m, w - m, m + ph

    def _panel(self, img, overlay, dets, speed, fps, recording, privacy, clock, s):
        x1, y1, x2, y2 = self._panel_rect(img, s)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 15, 15), -1)

    def _panel_text(self, img, dets, speed, fps, recording, privacy, clock, s):
        x1, y1, x2, y2 = self._panel_rect(img, s)
        t = max(1, int(1 * s))
        L = int(14 * s)
        for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(img, (px, py), (px + dx * L, py), ACCENT, t + 1, AA)
            cv2.line(img, (px, py), (px, py + dy * L), ACCENT, t + 1, AA)

        pad = int(14 * s)
        x = x1 + pad
        y = y1 + int(26 * s)
        cv2.putText(img, self.title, (x, y), FONT_B, 0.5 * s, ACCENT, t, AA)
        clock = clock or time.strftime("%H:%M:%S")
        (cw, _), _ = cv2.getTextSize(clock, FONT, 0.45 * s, t)
        cv2.putText(img, clock, (x2 - pad - cw, y), FONT, 0.45 * s, TEXT, t, AA)
        cv2.line(img, (x, y + int(8 * s)), (x2 - pad, y + int(8 * s)), ACCENT, t, AA)

        # speed
        y += int(58 * s)
        if speed is not None and speed.kmh is not None:
            val = f"~{speed.kmh:.0f}"
        else:
            val = "--"
        cv2.putText(img, val, (x, y), FONT_B, 1.5 * s, TEXT, max(2, int(2 * s)), AA)
        (vw, _), _ = cv2.getTextSize(val, FONT_B, 1.5 * s, max(2, int(2 * s)))
        cv2.putText(img, "km/h", (x + vw + int(8 * s), y), FONT, 0.55 * s, ACCENT, t, AA)
        cv2.putText(img, "SPD EST", (x2 - pad - int(62 * s), y - int(26 * s)), FONT, 0.4 * s, ACCENT, t, AA)

        # object counts
        y += int(30 * s)
        counts = Counter(d.name for d in dets)
        items = [f"{self.short.get(k, k.upper())} {n}" for k, n in counts.most_common(3)]
        line = "  ".join(items) if items else "NO TARGETS"
        cv2.putText(img, f"OBJ {len(dets):>2}", (x, y), FONT, 0.45 * s, ACCENT, t, AA)
        cv2.putText(img, line, (x + int(62 * s), y), FONT, 0.42 * s, TEXT, t, AA)

        # status row
        y += int(26 * s)
        fps_txt = f"FPS {fps:4.1f}" if fps else "FPS --"
        cv2.putText(img, fps_txt, (x, y), FONT, 0.45 * s, TEXT, t, AA)
        cv2.putText(img, f"PRIV {privacy}", (x + int(92 * s), y), FONT, 0.45 * s,
                    (120, 255, 120) if privacy == "ON" else (60, 60, 255), t, AA)

        y += int(26 * s)
        if recording:
            if int(time.time() * 2) % 2 == 0:
                cv2.circle(img, (x + int(6 * s), y - int(5 * s)), int(6 * s), (40, 40, 255), -1, AA)
            cv2.putText(img, "REC", (x + int(18 * s), y), FONT_B, 0.5 * s, (40, 40, 255), t, AA)
        else:
            cv2.putText(img, "STBY", (x, y), FONT, 0.45 * s, (160, 160, 160), t, AA)
