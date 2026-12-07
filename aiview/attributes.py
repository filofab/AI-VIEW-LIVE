"""Zero-shot recognition of vehicle attributes with CLIP, on the PC.

One image encoding per crop gives every attribute at once: the crop embedding
is compared with precomputed text embeddings ("a photo of a red car", "a photo
of a Fiat Panda", ...). Results for the same tracked vehicle are averaged over
several crops (bigger crops weigh more), so the answer gets steadier as the car
comes closer.

It also looks at the whole frame now and then to recognise the *host* vehicle
(your own car) when the camera sees its interior, and the colour of its hood.

Everything runs in a background thread so the live loop never waits for it.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

log = logging.getLogger(__name__)

# --------------------------------------------------------------------- vocab
CAR_MODELS: dict[str, list[str]] = {
    "Fiat": ["Panda", "500", "500X", "500L", "Punto", "Grande Punto", "Tipo", "Bravo", "Doblò",
             "Ducato", "Fiorino", "Multipla", "Seicento", "600", "Qubo", "Freemont"],
    "Lancia": ["Ypsilon", "Musa", "Delta"],
    "Alfa Romeo": ["Giulietta", "Giulia", "Stelvio", "Tonale", "MiTo", "147", "159", "Junior"],
    "Abarth": ["595"],
    "Volkswagen": ["Golf", "Polo", "up!", "T-Roc", "T-Cross", "Tiguan", "Passat", "Touran",
                   "ID.3", "ID.4", "Transporter", "Caddy", "Taigo"],
    "Audi": ["A1", "A3", "A4", "A6", "Q2", "Q3", "Q5", "Q7", "Q8", "e-tron"],
    "BMW": ["1 Series", "2 Series", "3 Series", "5 Series", "X1", "X2", "X3", "X5", "i3", "iX"],
    "Mercedes-Benz": ["A-Class", "B-Class", "C-Class", "E-Class", "CLA", "GLA", "GLB", "GLC",
                      "GLE", "Sprinter", "Vito"],
    "Smart": ["ForTwo", "ForFour", "#1"],
    "Renault": ["Clio", "Captur", "Megane", "Twingo", "Scenic", "Kangoo", "Zoe", "Austral", "Arkana"],
    "Dacia": ["Sandero", "Duster", "Spring", "Jogger", "Logan"],
    "Peugeot": ["108", "208", "2008", "308", "3008", "5008", "Partner", "Rifter"],
    "Citroën": ["C1", "C3", "C3 Aircross", "C4", "C5 Aircross", "Berlingo", "Ami"],
    "Opel": ["Corsa", "Astra", "Mokka", "Crossland", "Grandland", "Meriva", "Zafira", "Karl"],
    "Ford": ["Fiesta", "Focus", "Puma", "Kuga", "EcoSport", "Ka", "Transit", "Mustang", "Ranger"],
    "Toyota": ["Aygo", "Yaris", "Yaris Cross", "Corolla", "C-HR", "RAV4", "Prius", "Land Cruiser", "Hilux"],
    "Nissan": ["Micra", "Juke", "Qashqai", "X-Trail", "Leaf", "Navara"],
    "Hyundai": ["i10", "i20", "i30", "Kona", "Tucson", "Ioniq 5", "Bayon", "Santa Fe"],
    "Kia": ["Picanto", "Rio", "Ceed", "Stonic", "Sportage", "Niro", "EV6", "Sorento", "XCeed"],
    "Suzuki": ["Swift", "Ignis", "Vitara", "S-Cross", "Jimny"],
    "Mazda": ["Mazda2", "Mazda3", "CX-3", "CX-30", "CX-5", "MX-5"],
    "Honda": ["Jazz", "Civic", "CR-V", "HR-V"],
    "Skoda": ["Fabia", "Octavia", "Kamiq", "Karoq", "Kodiaq", "Superb", "Scala", "Enyaq"],
    "Seat": ["Ibiza", "Leon", "Arona", "Ateca", "Mii"],
    "Cupra": ["Formentor", "Born", "Leon"],
    "Jeep": ["Renegade", "Compass", "Wrangler", "Avenger", "Grand Cherokee"],
    "Land Rover": ["Range Rover Evoque", "Range Rover Sport", "Defender", "Discovery Sport"],
    "Volvo": ["XC40", "XC60", "XC90", "V40", "V60", "EX30"],
    "Mini": ["Cooper", "Countryman", "Clubman"],
    "Tesla": ["Model 3", "Model Y", "Model S", "Model X"],
    "MG": ["ZS", "MG4", "HS", "MG3"],
    "BYD": ["Atto 3", "Dolphin", "Seal"],
    "Porsche": ["911", "Cayenne", "Macan", "Taycan", "Panamera"],
    "Ferrari": ["Roma", "F8", "Purosangue"],
    "Lamborghini": ["Urus", "Huracán"],
    "Maserati": ["Levante", "Ghibli", "Grecale"],
    "DS": ["DS 3", "DS 7"],
    "Mitsubishi": ["Outlander", "Space Star", "ASX"],
    "Subaru": ["Forester", "XV"],
    "Lexus": ["NX", "RX", "UX"],
    "Iveco": ["Daily"],
    "Piaggio": ["Porter", "Ape"],
    "Chevrolet": ["Spark", "Camaro"],
    "Dodge": ["Challenger", "Charger"],
}

COLORS = [("white", "BIANCO"), ("black", "NERO"), ("gray", "GRIGIO"), ("silver", "ARGENTO"),
          ("red", "ROSSO"), ("blue", "BLU"), ("dark blue", "BLU"), ("light blue", "AZZURRO"),
          ("green", "VERDE"), ("yellow", "GIALLO"), ("orange", "ARANCIONE"), ("brown", "MARRONE"),
          ("beige", "BEIGE"), ("burgundy", "BORDEAUX")]

CAR_BODIES = [("small city car", "UTILITARIA"), ("hatchback", "UTILITARIA"), ("sedan", "BERLINA"),
              ("station wagon", "STATION WAGON"), ("SUV", "SUV"), ("compact crossover SUV", "CROSSOVER"),
              ("coupe", "COUPÉ"), ("convertible", "CABRIO"), ("minivan", "MONOVOLUME"),
              ("pickup truck", "PICKUP"), ("cargo van", "FURGONE"), ("sports car", "SPORTIVA")]

TRUCK_BODIES = [("cargo van", "FURGONE"), ("box truck", "AUTOCARRO"), ("pickup truck", "PICKUP"),
                ("semi-trailer truck", "TIR"), ("garbage truck", "NETTEZZA URBANA"),
                ("tow truck", "CARRO ATTREZZI"), ("fire truck", "POMPIERI"), ("ambulance", "AMBULANZA"),
                ("camper van", "CAMPER"), ("concrete mixer truck", "BETONIERA")]

SPECIALS = [("an ordinary private car", None), ("an Italian police car of the Polizia di Stato", "POLIZIA"),
            ("an Italian Carabinieri car", "CARABINIERI"), ("a taxi", "TAXI"), ("an ambulance", "AMBULANZA"),
            ("a municipal police car", "POLIZIA LOCALE"), ("a driving school car", "SCUOLA GUIDA")]

SCENES = [("a photo of the dashboard and steering wheel inside a car", "interior"),
          ("a photo of the interior of a car from the driver seat", "interior"),
          ("a view of the road through the windshield of a car", "road"),
          ("a photo of a street with buildings", "street"),
          ("a photo of a parking lot", "street"),
          ("a photo of a room inside a house", "home")]

MODEL_TEMPLATES = ["a photo of a {}.", "a photo of a {}, a type of car.", "a {} parked on the street.",
                   "a {} driving on the road."]
INTERIOR_TEMPLATES = ["the dashboard and steering wheel of a {}.", "the interior of a {}.",
                      "the steering wheel logo of a {}."]


def _all_models() -> list[tuple[str, str]]:
    return [(mk, md) for mk, mds in CAR_MODELS.items() for md in mds]


# ------------------------------------------------------------------- helpers
def _best_label(pairs, probs) -> tuple[str, float]:
    """Label with the highest total probability (several prompts can share a label)."""
    tot: dict[str, float] = {}
    for (_, lab), p in zip(pairs, probs):
        tot[lab] = tot.get(lab, 0.0) + float(p)
    lab = max(tot, key=tot.get)
    return lab, tot[lab]


def square_pad(img: np.ndarray, value: int = 114) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.full((s, s, 3), value, np.uint8)
    y, x = (s - h) // 2, (s - w) // 2
    out[y:y + h, x:x + w] = img
    return out


@dataclass
class _Agg:
    """Weighted average of probability vectors for one attribute set."""
    sums: dict = field(default_factory=dict)
    weight: dict = field(default_factory=dict)

    def add(self, key: str, probs: np.ndarray, w: float, decay: float = 1.0) -> None:
        """decay < 1 makes it a moving average that follows recent samples."""
        if key in self.sums:
            self.sums[key] = self.sums[key] * decay + probs * w
            self.weight[key] = self.weight[key] * decay + w
        else:
            self.sums[key] = probs * w
            self.weight[key] = w

    def get(self, key: str):
        if key not in self.sums:
            return None
        return self.sums[key] / max(self.weight[key], 1e-6)


class Recognizer:
    """CLIP attributes for vehicle crops (per track) and for whole frames (host car)."""

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.model_name = cfg.get("clip_model", "ViT-B-16")
        self.pretrained = cfg.get("clip_pretrained", "laion2b_s34b_b88k")
        self.ready = False
        self.error: str | None = None
        self._q: queue.Queue = queue.Queue(maxsize=64)
        self._lock = threading.Lock()
        self._tracks: dict[int, _Agg] = {}
        self._host = _Agg()
        self._host_n = 0
        self._hood = _Agg()
        self._closed = False
        self.jobs_done = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- submit
    def submit_vehicle(self, track_id: int, crop_bgr: np.ndarray, cls: str, weight: float = 1.0) -> bool:
        return self._put(("veh", track_id, crop_bgr, cls, weight))

    def submit_scene(self, frame_bgr: np.ndarray) -> bool:
        return self._put(("scene", None, frame_bgr, None, 1.0))

    def submit_hood(self, crop_bgr: np.ndarray) -> bool:
        return self._put(("hood", None, crop_bgr, None, 1.0))

    def _put(self, job) -> bool:
        if not self.ready:
            return False
        try:
            self._q.put_nowait(job)
            return True
        except queue.Full:
            return False

    def forget(self, track_id: int) -> None:
        with self._lock:
            self._tracks.pop(track_id, None)

    def reset(self, host: bool = False) -> None:
        """Forget per-vehicle guesses (track ids start again). The host car is
        the same after a pause, so its guess stays unless ``host`` is True."""
        with self._lock:
            self._tracks.clear()
            if host:
                self._host = _Agg()
                self._host_n = 0
                self._hood = _Agg()

    def close(self) -> None:
        self._closed = True
        self._q.put(None)

    # ---------------------------------------------------------------- results
    def vehicle(self, track_id: int, cls: str) -> dict | None:
        """Best guesses for a tracked vehicle, or None if nothing yet."""
        with self._lock:
            agg = self._tracks.get(track_id)
            if agg is None:
                return None
            body_key = {"car": "body_car", "truck": "body_truck"}.get(cls)
            color, model, special = (agg.get(k) for k in ("color", "model", "special"))
            body = agg.get(body_key) if body_key else None
        out = {}
        if color is not None:
            out["color"], out["color_p"] = _best_label(COLORS, color)
        if body is not None:
            out["body"], out["body_p"] = _best_label(CAR_BODIES if cls == "car" else TRUCK_BODIES, body)
        if model is not None and cls in ("car", "truck"):
            models = self._models
            i = int(np.argmax(model))
            by_make: dict[str, float] = {}
            for (mk, _), p in zip(models, model):
                by_make[mk] = by_make.get(mk, 0.0) + float(p)
            make = max(by_make, key=by_make.get)
            out["make"], out["make_p"] = make, by_make[make]
            out["model"], out["model_p"] = models[i][1], float(model[i])
            out["model_make"] = models[i][0]
        if special is not None:
            i = int(np.argmax(special))
            if SPECIALS[i][1] and special[i] > 0.6:
                out["special"] = SPECIALS[i][1]
        return out

    def host(self) -> dict:
        """What the frame shows overall and, if it is a car interior, which car."""
        with self._lock:
            scene, imake, hood = self._host.get("scene"), self._host.get("imodel"), self._hood.get("color")
            n = self._host_n
        out: dict = {"samples": n}
        if scene is not None:
            kinds: dict[str, float] = {}
            for (_, k), p in zip(SCENES, scene):
                kinds[k] = kinds.get(k, 0.0) + float(p)
            out["scene"] = max(kinds, key=kinds.get)
            out["interior_p"] = kinds.get("interior", 0.0)
        if imake is not None:
            by_make: dict[str, float] = {}
            for (mk, _), p in zip(self._models, imake):
                by_make[mk] = by_make.get(mk, 0.0) + float(p)
            make = max(by_make, key=by_make.get)
            i = int(np.argmax(imake))
            out.update(make=make, make_p=by_make[make], model=self._models[i][1],
                       model_make=self._models[i][0], model_p=float(imake[i]))
        if hood is not None:
            out["hood"], out["hood_p"] = _best_label(COLORS, hood)
        return out

    # ----------------------------------------------------------------- worker
    def _load(self):
        import open_clip
        import torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained, device=dev,
            precision="fp16" if dev == "cuda" else "fp32")
        model.eval()
        tok = open_clip.get_tokenizer(self.model_name)
        self._torch, self._dev, self._model, self._pre = torch, dev, model, preprocess
        self._scale = float(model.logit_scale.exp().item())
        self._models = _all_models()
        names = [f"{mk} {md}" if not md.startswith(mk) else md for mk, md in self._models]

        def embed(prompts: list[str], templates: list[str] | None = None) -> np.ndarray:
            templates = templates or ["{}"]
            with torch.no_grad():
                e = model.encode_text(tok([t.format(p) for p in prompts for t in templates]).to(dev)).float()
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.reshape(len(prompts), len(templates), -1).mean(1)
            return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()

        self._text = {
            "color_car": embed([f"a photo of a {c} car." for c, _ in COLORS]),
            "color_veh": embed([f"a photo of a {c} vehicle." for c, _ in COLORS]),
            "color_hood": embed([f"the {c} hood of a car seen from the driver seat." for c, _ in COLORS]),
            "body_car": embed([f"a photo of a {b}." for b, _ in CAR_BODIES]),
            "body_truck": embed([f"a photo of a {b}." for b, _ in TRUCK_BODIES]),
            "model": embed(names, MODEL_TEMPLATES),
            "special": embed([s for s, _ in SPECIALS], ["a photo of {}."]),
            "scene": embed([s for s, _ in SCENES]),
            "imodel": embed(names, INTERIOR_TEMPLATES),
        }

    def _encode(self, imgs: list[np.ndarray]) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        batch = torch.stack([self._pre(Image.fromarray(cv2.cvtColor(square_pad(im), cv2.COLOR_BGR2RGB)))
                             for im in imgs]).to(self._dev)
        if self._dev == "cuda":
            batch = batch.half()
        with torch.no_grad():
            e = self._model.encode_image(batch).float()
        e = e / e.norm(dim=-1, keepdim=True)
        return e.cpu().numpy()

    def _probs(self, emb: np.ndarray, key: str) -> np.ndarray:
        logits = self._scale * emb @ self._text[key].T
        logits -= logits.max()
        p = np.exp(logits)
        return p / p.sum()

    def _run(self):
        try:
            t0 = time.time()
            self._load()
            self.ready = True
            log.info("CLIP pronto in %.1fs", time.time() - t0)
        except Exception as e:  # noqa: BLE001
            self.error = f"riconoscimento modelli non disponibile: {e}"
            log.warning(self.error)
            return
        while not self._closed:
            job = self._q.get()
            if job is None:
                return
            jobs = [job]
            while len(jobs) < 8:  # batch whatever else is waiting
                try:
                    j = self._q.get_nowait()
                except queue.Empty:
                    break
                if j is None:
                    self._closed = True
                    break
                jobs.append(j)
            try:
                embs = self._encode([j[2] for j in jobs])
            except Exception as e:  # noqa: BLE001
                log.warning("CLIP: %s", e)
                continue
            with self._lock:
                for (kind, tid, _, cls, w), emb in zip(jobs, embs):
                    if kind == "veh":
                        agg = self._tracks.setdefault(tid, _Agg())
                        car = cls == "car"
                        agg.add("color", self._probs(emb, "color_car" if car else "color_veh"), w)
                        if cls in ("car", "truck"):  # the two body lists differ: keep them apart
                            key = "body_car" if car else "body_truck"
                            agg.add(key, self._probs(emb, key), w)
                            agg.add("model", self._probs(emb, "model"), w)
                        if car:
                            agg.add("special", self._probs(emb, "special"), w)
                    elif kind == "scene":
                        sp = self._probs(emb, "scene")
                        self._host.add("scene", sp, 1.0, decay=0.6)
                        interior = sum(p for (_, k), p in zip(SCENES, sp) if k == "interior")
                        if interior > 0.5:  # only learn the host car from interior views
                            self._host.add("imodel", self._probs(emb, "imodel"), interior)
                            self._host_n += 1
                    elif kind == "hood":
                        self._hood.add("color", self._probs(emb, "color_hood"), 1.0)
                self.jobs_done += len(jobs)
