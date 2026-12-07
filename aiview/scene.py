"""Everything the camera has seen, with the details the phone draws.

For every tracked object it keeps its history; vehicles also get:
  - colour, body type, make/model (CLIP on the PC, optionally refined in the cloud),
  - moving / stopped, by comparing how the vehicle moves on the road with how a
    parked car would move given our own speed and turning,
  - whether a plate was found (and blurred).
It also counts what has been seen in the session, keeps the last 50 vehicles
(blurred crops) for the gallery, and describes the host car when the camera
looks at its interior.

``state()`` returns a compact JSON-ready dict for one frame.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from .labels import VEHICLES_WITH_MODELS, group, label

GALLERY_CLASSES = {"car", "truck", "bus", "motorcycle"}
RECOGNIZE_CLASSES = {"car", "truck", "bus", "motorcycle"}
STATUS_TEXT = {"MOVING": "IN MOVIMENTO", "STOPPED": "FERMO"}
COMPASS = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]


@dataclass
class Track:
    id: int
    name: str
    first_t: float
    clock: str
    last_t: float = 0.0
    hits: int = 0
    box: tuple = (0.0, 0.0, 0.0, 0.0)
    conf: float = 0.0
    samples: deque = field(default_factory=lambda: deque(maxlen=60))  # (t, xb, yb, yaw_off)
    status: str | None = None
    _cand: str | None = None
    _cand_n: int = 0
    obj_ms: float | None = None
    dist_m: float | None = None
    plate: bool = False
    jobs: int = 0
    job_area: float = 0.0
    job_t: float = -1e9
    lights: deque = field(default_factory=lambda: deque(maxlen=7))
    gid: int | None = None
    gallery_area: float = 0.0
    counted: bool = False
    identified: bool = False
    cloud: dict | None = None
    cloud_asked: bool = False
    votes: dict = field(default_factory=dict)  # class name -> recent confidence

    def vote(self, name: str, conf: float) -> None:
        """The detector may flip between close classes (bus/truck, car/truck)
        from frame to frame: the track keeps the class seen most, recently."""
        for k in self.votes:
            self.votes[k] *= 0.97
        self.votes[name] = self.votes.get(name, 0.0) + max(conf, 0.05)
        best = max(self.votes, key=self.votes.get)
        if best != self.name and self.votes[best] > 1.25 * self.votes.get(self.name, 0.0):
            self.name = best


def traffic_light_color(crop: np.ndarray) -> str | None:
    """Lit colour of a traffic light crop: bright, saturated pixels by hue."""
    if crop.size == 0 or min(crop.shape[:2]) < 6:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hch, sat, val = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    lit = (val > 170) & (sat > 90)
    if lit.sum() < max(4, 0.01 * lit.size):
        return None
    hues = hch[lit]
    red = int(((hues <= 10) | (hues >= 165)).sum())
    yellow = int(((hues > 10) & (hues <= 35)).sum())
    green = int(((hues >= 45) & (hues <= 100)).sum())
    best = max((red, "ROSSO"), (yellow, "GIALLO"), (green, "VERDE"))
    return best[1] if best[0] >= 0.4 * len(hues) else None


class Scene:
    def __init__(self, speed_est, recognizer=None, cloud=None, cfg: dict | None = None,
                 gallery_size: int = 50):
        cfg = cfg or {}
        self.speed = speed_est          # gives the road geometry (ground_point)
        self.rec = recognizer
        self.cloud = cloud
        self.min_rec_frac = float(cfg.get("min_box_frac", 0.08))
        self.max_jobs = int(cfg.get("max_jobs_per_track", 5))
        self.gallery_size = gallery_size
        self.hood_frac = float(getattr(speed_est.cfg, "hood_frac", 0.9))
        self.gps: dict | None = None
        self.weather = None
        self._lock = threading.Lock()  # gallery is also read by the web server threads
        # kept for the whole session, also across reset() (page reload, phone paused)
        self._uniq = {"veh": set(), "ppl": set(), "ani": set(), "obj": set(), "plates": set(), "id": set()}
        self.gallery: OrderedDict[int, dict] = OrderedDict()
        self.crops: dict[int, bytes] = {}
        self.gallery_version = 0
        self._gid = 0
        self._epoch = 0  # tracker ids restart after a reset: (epoch, id) stays unique
        self.reset()

    def reset(self) -> None:
        """Forget what is in view now (tracks, motion). The gallery and the
        session counters stay."""
        self._epoch += 1
        self.tracks: dict[int, Track] = {}
        self._yaw_off = 0.0
        self._dets = []
        if self.cloud is not None:
            self.cloud.reset()
        self._last_scene_t = -1e9
        self._last_hood_t = -1e9
        self._last_gal_refresh = -1e9
        self.ego_ms: float | None = None
        self.ego_src: str | None = None
        self._wh = (1, 1)
        if self.rec is not None:
            self.rec.reset()

    # ------------------------------------------------------------------ input
    def set_gps(self, fix: dict) -> None:
        """From the phone: lat, lon, acc (m), speed (m/s or None), heading (deg or None)."""
        import time
        self.gps = {**fix, "rx": time.monotonic()}
        if self.weather is not None:
            self.weather.update(fix.get("lat"), fix.get("lon"))

    def _gps_fresh(self) -> dict | None:
        import time
        g = self.gps
        if g is None or time.monotonic() - g["rx"] > 3.0:
            return None
        return g

    def update(self, t: float, frame: np.ndarray, shown: np.ndarray, dets, plate_tracks=(),
               video_kmh: float | None = None, yaw_px: float | None = None) -> None:
        """``frame`` is the raw camera image (used for recognition, never shown);
        ``shown`` is the blurred one (used for gallery crops)."""
        H, W = frame.shape[:2]
        self._wh = (W, H)
        self._dets = dets
        self._yaw_off += yaw_px or 0.0

        g = self._gps_fresh()
        if g is not None and g.get("speed") is not None and (g.get("acc") or 99) <= 30:
            self.ego_ms, self.ego_src = max(0.0, float(g["speed"])), "GPS"
        elif video_kmh is not None:
            self.ego_ms, self.ego_src = video_kmh / 3.6, "VIDEO"
        else:
            self.ego_ms, self.ego_src = None, None

        clock = datetime.now().strftime("%H:%M:%S")
        for d in dets:
            if d.track_id is None:
                continue
            tr = self.tracks.get(d.track_id)
            if tr is None or group(tr.name) != group(d.name):  # a reused id: new object
                tr = Track(d.track_id, d.name, first_t=t, clock=clock)
                self.tracks[d.track_id] = tr
            tr.vote(d.name, d.conf)
            tr.last_t, tr.box, tr.conf = t, d.box, d.conf
            tr.hits += 1
            gr = group(tr.name)
            if d.track_id in plate_tracks:
                tr.plate = True
                self._uniq["plates"].add((self._epoch, d.track_id))
            if tr.hits >= 5 and not tr.counted:  # ignore one-frame flickers
                tr.counted = True
                key = {"vehicle": "veh", "person": "ppl", "animal": "ani"}.get(gr, "obj")
                self._uniq[key].add((self._epoch, d.track_id))
            if gr == "vehicle":
                self._vehicle(tr, t, frame, shown, W, H)
            elif tr.name == "traffic light":
                x1, y1, x2, y2 = (int(v) for v in d.box)
                tr.lights.append(traffic_light_color(frame[max(0, y1):y2, max(0, x1):x2]))

        for tid in [k for k, tr in self.tracks.items() if t - tr.last_t > 3.0]:
            self.tracks.pop(tid)
            if self.rec is not None:
                self.rec.forget(tid)

        if self.rec is not None and self.rec.ready:
            if t - self._last_scene_t >= 1.0:
                if self.rec.submit_scene(frame):
                    self._last_scene_t = t
                    self.maybe_ask_cloud_host(shown)
            host = self.rec.host()
            if (host.get("scene") == "road" and self.hood_frac < 0.97
                    and t - self._last_hood_t >= 2.0):
                hood = frame[int(self.hood_frac * H):, int(0.2 * W):int(0.8 * W)]
                if hood.shape[0] >= 8 and self.rec.submit_hood(hood.copy()):
                    self._last_hood_t = t

        if t - self._last_gal_refresh >= 1.0:  # labels of gallery cars still in view
            self._last_gal_refresh = t
            self._refresh_gallery()

    # --------------------------------------------------------------- vehicles
    def _vehicle(self, tr: Track, t, frame, shown, W, H) -> None:
        x1, y1, x2, y2 = tr.box
        bw, bh = x2 - x1, y2 - y1
        # ground-contact point, only when the box is not cut by the frame
        if y2 < 0.985 * H and x1 > 2 and x2 < W - 2:
            tr.samples.append((t, (x1 + x2) / 2.0, y2, self._yaw_off))
        self._update_status(tr, t, W, H)

        # recognition: a few crops per vehicle, each bigger than the last
        if (self.rec is not None and tr.name in RECOGNIZE_CLASSES and tr.hits >= 3
                and tr.jobs < self.max_jobs and bh >= self.min_rec_frac * H
                and t - tr.job_t >= 0.4 and bw * bh >= tr.job_area * 1.5):
            crop = _crop(frame, tr.box, 0.06)
            if crop is not None and self.rec.submit_vehicle(
                    tr.id, crop, tr.name, float(np.clip(math.sqrt(bw * bh) / 150.0, 0.3, 3.0))):
                tr.jobs += 1
                tr.job_area, tr.job_t = bw * bh, t

        if (self.cloud is not None and self.cloud.accepting and not tr.cloud_asked
                and tr.name in VEHICLES_WITH_MODELS and bh >= 0.22 * H and tr.hits >= 8):
            crop = _crop(shown, tr.box, 0.06)  # blurred plates and faces only
            if crop is not None and self.cloud.submit(("veh", self._epoch, tr.id), crop, kind="vehicle"):
                tr.cloud_asked = True
        if self.cloud is not None and tr.cloud is None:
            tr.cloud = self.cloud.result(("veh", self._epoch, tr.id))

        if tr.name in GALLERY_CLASSES and tr.hits >= 5 and bh >= 0.07 * H:
            if tr.gid is None or bw * bh >= tr.gallery_area * 1.4:
                crop = _crop(shown, tr.box, 0.05)
                if crop is not None:
                    if crop.shape[1] > 360:
                        crop = cv2.resize(crop, (360, int(crop.shape[0] * 360 / crop.shape[1])),
                                          interpolation=cv2.INTER_AREA)
                    ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if ok:
                        self._gallery_put(tr, jpg.tobytes())
                        tr.gallery_area = bw * bh

    def _update_status(self, tr: Track, t, W, H) -> None:
        pts = []
        for (ti, xb, yb, yaw_i) in tr.samples:
            if t - ti > 1.2:
                continue
            # bring old positions into the current camera orientation (undo turning)
            gp = self.speed.ground_point(xb + (self._yaw_off - yaw_i), yb, W, H)
            if gp is not None:
                pts.append((ti, gp[0], gp[1]))
        if len(pts) < 6 or pts[-1][0] - pts[0][0] < 0.5:
            return
        ts = np.array([p[0] for p in pts]) - t
        X = np.array([p[1] for p in pts])
        Z = np.array([p[2] for p in pts])
        z = float(np.median(Z))
        tr.dist_m = z
        if z > 40.0 or self.ego_ms is None:
            return
        vz = float(np.polyfit(ts, Z, 1)[0])
        vx = float(np.polyfit(ts, X, 1)[0])
        v_obj = math.hypot(vz + self.ego_ms, vx)  # its own speed over the road
        thr = 2.5 + 0.004 * z * z                 # far away = noisier = more tolerance
        cand = "MOVING" if v_obj > thr else "STOPPED" if v_obj < 0.5 * thr else None
        if cand is None:
            return
        if cand == tr._cand:
            tr._cand_n += 1
        else:
            tr._cand, tr._cand_n = cand, 1
        if tr._cand_n >= 3 or tr.status is None:
            tr.status = cand
        tr.obj_ms = v_obj if tr.obj_ms is None else tr.obj_ms + 0.3 * (v_obj - tr.obj_ms)

    # ----------------------------------------------------------------- cards
    def card(self, tr: Track) -> dict:
        a = self.rec.vehicle(tr.id, tr.name) if self.rec is not None else None
        c = tr.cloud
        out = {"title": label(tr.name), "sub": None, "color": None, "body": None, "special": None,
               "conf": None, "src": None}
        if a:
            if a.get("model_p", 0) >= 0.30 and a.get("model_make") == a.get("make") and tr.name in VEHICLES_WITH_MODELS:
                out.update(title=f"{a['make']} {a['model']}".upper(), conf=round(a["model_p"], 2), src="LOCALE")
            elif a.get("make_p", 0) >= 0.45 and tr.name in VEHICLES_WITH_MODELS:
                out.update(title=a["make"].upper(), conf=round(a["make_p"], 2), src="LOCALE")
            if a.get("color_p", 0) >= 0.25:
                out["color"] = a["color"]
            if a.get("body_p", 0) >= 0.30:
                out["body"] = a["body"]
            out["special"] = a.get("special")
        if c and c.get("make"):
            title = " ".join(x for x in (c.get("make"), c.get("model")) if x).upper()
            out.update(title=title, sub=(c.get("generation") or c.get("years") or None),
                       conf=c.get("confidence"), src="CLOUD")
            out["color"] = (c.get("color") or out["color"])
            out["body"] = (c.get("body") or out["body"])
            if c.get("special"):
                out["special"] = c["special"]
        if out["sub"]:
            out["sub"] = str(out["sub"]).upper()
        if out["src"] and not tr.identified:
            tr.identified = True
            self._uniq["id"].add((self._epoch, tr.id))
        out["status"] = STATUS_TEXT.get(tr.status)
        out["kmh"] = (round(tr.obj_ms * 3.6) if tr.status == "MOVING" and tr.obj_ms is not None
                      and tr.dist_m is not None and tr.dist_m < 30 else None)
        out["dist"] = round(tr.dist_m) if tr.dist_m is not None and tr.dist_m < 60 else None
        out["plate"] = tr.plate
        out["resolving"] = out["src"] is None and tr.jobs > 0
        out["since"] = tr.clock
        return out

    # --------------------------------------------------------------- gallery
    def _gallery_put(self, tr: Track, jpg: bytes) -> None:
        entry_new = tr.gid is None
        if entry_new:
            self._gid += 1
            tr.gid = self._gid
        entry = self._gallery_entry(tr)
        with self._lock:
            self.crops[tr.gid] = jpg
            self.gallery[tr.gid] = entry
            if entry_new:
                self.gallery.move_to_end(tr.gid)
            while len(self.gallery) > self.gallery_size:
                gid, _ = self.gallery.popitem(last=False)
                self.crops.pop(gid, None)
            self.gallery_version += 1
            entry["v"] = self.gallery_version

    def _gallery_entry(self, tr: Track) -> dict:
        c = self.card(tr)
        return {"id": tr.gid, "label": label(tr.name), "title": c["title"], "sub": c["sub"],
                "color": c["color"], "body": c["body"], "status": c["status"], "conf": c["conf"],
                "src": c["src"], "plate": c["plate"], "clock": tr.clock, "special": c["special"],
                "v": self.gallery_version}

    def _refresh_gallery(self) -> None:
        changed = False
        for tr in self.tracks.values():
            if tr.gid is not None and tr.gid in self.gallery:
                new = self._gallery_entry(tr)
                old = self.gallery[tr.gid]
                if {k: v for k, v in new.items() if k != "v"} != {k: v for k, v in old.items() if k != "v"}:
                    new["v"] = old["v"]  # same image: keep its cache key
                    with self._lock:
                        if tr.gid in self.gallery:
                            self.gallery[tr.gid] = new
                    changed = True
        if changed:
            with self._lock:
                self.gallery_version += 1

    def gallery_list(self) -> list[dict]:
        with self._lock:
            return list(reversed(self.gallery.values()))  # newest first

    def crop(self, gid: int) -> bytes | None:
        with self._lock:
            return self.crops.get(gid)

    # ------------------------------------------------------------------ host
    def host_info(self) -> dict | None:
        if self.rec is None or not self.rec.ready:
            return None
        h = self.rec.host()
        lines = []
        make, mp = h.get("make"), h.get("make_p", 0.0)
        best, conf = None, 0.0
        if make and h.get("samples", 0) >= 2:
            lines.append(["VOLANTE // MARCHIO", make.upper(), round(mp, 2)])
            best, conf = make.upper(), mp
            if h.get("model_make") == make and h.get("model_p", 0) >= 0.15:
                name = f"{make} {h['model']}".upper()
                lines.append(["INTERNI // FORME", name, round(h["model_p"], 2)])
                if h["model_p"] >= 0.25:
                    best, conf = name, max(mp, h["model_p"])
        if h.get("hood") and h.get("hood_p", 0) >= 0.25:
            lines.append(["COFANO // COLORE", h["hood"], round(h["hood_p"], 2)])
        cloud = self.cloud.result(("host", 0)) if self.cloud is not None else None
        if cloud and cloud.get("make"):
            best = " ".join(x for x in (cloud.get("make"), cloud.get("model")) if x).upper()
            conf = cloud.get("confidence") or conf
            if cloud.get("generation"):
                lines.append(["GENERAZIONE", str(cloud["generation"]).upper(), conf])
        state = ("CONFERMATA" if conf >= 0.6 and h.get("samples", 0) >= 5 else
                 "PROBABILE" if conf >= 0.35 else "IN ATTESA")
        return {"scene": h.get("scene"), "interior": round(h.get("interior_p", 0.0), 2),
                "lines": lines, "best": best, "conf": round(conf, 2), "state": state}

    def maybe_ask_cloud_host(self, frame_shown: np.ndarray) -> None:
        """Send one interior view to the cloud once the local model is fairly sure it is one."""
        if self.cloud is None or not self.cloud.accepting or self.rec is None or not self.rec.ready:
            return
        h = self.rec.host()
        if h.get("scene") == "interior" and h.get("interior_p", 0) > 0.7 and h.get("samples", 0) >= 3:
            self.cloud.submit(("host", 0), frame_shown, kind="host")

    # ----------------------------------------------------------------- state
    def counters(self) -> dict:
        mov = sum(1 for d in self._dets if d.track_id in self.tracks and group(d.name) == "vehicle"
                  and self.tracks[d.track_id].status == "MOVING")
        stop = sum(1 for d in self._dets if d.track_id in self.tracks and group(d.name) == "vehicle"
                   and self.tracks[d.track_id].status == "STOPPED")
        u = self._uniq
        return {"veh": len(u["veh"]), "ppl": len(u["ppl"]), "ani": len(u["ani"]), "obj": len(u["obj"]),
                "plates": len(u["plates"]), "id": len(u["id"]), "mov": mov, "stop": stop,
                "vis": len(self._dets)}

    def state(self) -> dict:
        W, H = self._wh
        objs = []
        for d in self._dets:
            tr = self.tracks.get(d.track_id) if d.track_id is not None else None
            name = tr.name if tr is not None else d.name  # the track's stable class
            o = {"id": d.track_id, "c": name, "l": label(name), "g": group(name),
                 "b": [round(d.x1 / W, 4), round(d.y1 / H, 4), round(d.x2 / W, 4), round(d.y2 / H, 4)],
                 "p": round(d.conf, 2)}
            if tr is not None:
                if group(name) == "vehicle":
                    o["card"] = self.card(tr)
                elif name == "traffic light":
                    seen = [c for c in tr.lights if c]
                    if seen:
                        o["light"] = max(set(seen), key=seen.count)
            objs.append(o)
        out = {"objs": objs, "cnt": self.counters(), "gal": self.gallery_version,
               "host": self.host_info()}
        ego = {"kmh": round(self.ego_ms * 3.6, 1) if self.ego_ms is not None else None, "src": self.ego_src}
        g = self._gps_fresh()
        if g is not None:
            hd = g.get("heading")
            ego["acc"] = round(g["acc"]) if g.get("acc") is not None else None
            if hd is not None and (g.get("speed") or 0) > 1.0:
                ego["hdg"] = f"{COMPASS[int((hd % 360) / 45 + 0.5) % 8]} {int(hd) % 360:03d}°"
        out["ego"] = ego
        if self.weather is not None and self.weather.data:
            out["env"] = self.weather.data
        return out


def _crop(img: np.ndarray, box, pad: float) -> np.ndarray | None:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    a, b = max(0, int(x1 - dx)), max(0, int(y1 - dy))
    c, d = min(W, int(x2 + dx)), min(H, int(y2 + dy))
    if c - a < 8 or d - b < 8:
        return None
    return img[b:d, a:c].copy()
