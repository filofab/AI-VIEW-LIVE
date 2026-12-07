"""Optional second opinion from Claude (Anthropic API) on vehicle crops and on
the host car's interior. The local CLIP guess is shown at once; when a cloud
answer arrives it replaces it (cards show "CLOUD" as the source).

Only images that are already blurred (plates, faces) are sent, never the GPS
position. Switched on by ``cloud.enabled: true`` in config.yaml or by the CLOUD
button on the phone; it needs a credential: an API key in the project file
.anthropic_key, the ANTHROPIC_API_KEY environment variable, or an ``ant auth
login`` profile. Nothing goes to the network while it has never been switched on.
A per-session cap on requests and on estimated spend stops it automatically.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# $ per million tokens (input, output), for the on-screen spend estimate only
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
          "claude-fable-5-2": (8.0, 40.0)}
# models that accept server-side refusal fallbacks
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5"}

SYSTEM = (
    "You label vehicles for the on-screen overlay of a dashcam video app. "
    "Identify make, model and generation only from visible design features (grille, lights, badges, body shape). "
    "If you are not reasonably sure, leave the field empty and lower the confidence: an empty answer is better than a guess. "
    "License plates and faces are blurred on purpose: never try to read or describe them. "
    "Write every value in Italian, in upper case (e.g. color 'GRIGIO SCURO', body 'SUV', "
    "generation '3ª SERIE (2019-OGGI)'). Make and model keep their official names."
)
PROMPTS = {
    "vehicle": "Which vehicle is this? Crop from a dashcam frame.",
    "host": ("This is the view from the driver's seat of the car the camera is in (dashboard, steering wheel, "
             "infotainment). Which car is it? Leave color, body and special empty."),
}
SCHEMA = {
    "type": "object",
    "properties": {
        "make": {"type": "string", "description": "Brand, empty if unsure"},
        "model": {"type": "string", "description": "Model name, empty if unsure"},
        "generation": {"type": "string", "description": "Generation or years, empty if unsure"},
        "color": {"type": "string"},
        "body": {"type": "string", "description": "UTILITARIA, BERLINA, STATION WAGON, SUV, CROSSOVER, COUPÉ, "
                                                  "CABRIO, MONOVOLUME, PICKUP, FURGONE, SPORTIVA, ..."},
        "special": {"type": "string", "description": "POLIZIA, CARABINIERI, POLIZIA LOCALE, TAXI, AMBULANZA, "
                                                     "VIGILI DEL FUOCO, SCUOLA GUIDA, or empty"},
        "confidence": {"type": "number", "description": "0 to 1, for make and model"},
    },
    "required": ["make", "model", "generation", "color", "body", "special", "confidence"],
    "additionalProperties": False,
}


KEY_FILE = Path(__file__).resolve().parents[1] / ".anthropic_key"


def _project_key() -> str | None:
    """An API key kept for this app only, in .anthropic_key (not in git).
    Unlike a user-wide ANTHROPIC_API_KEY, it changes nothing for other tools.
    None: the SDK looks for ANTHROPIC_API_KEY or an `ant auth login` profile."""
    if os.environ.get("ANTHROPIC_API_KEY") or not KEY_FILE.is_file():
        return None
    return KEY_FILE.read_text(encoding="utf-8-sig").strip() or None


class CloudRecognizer:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.on = bool(cfg.get("enabled", False))  # the user's switch (config, or the phone's CLOUD button)
        self.model = str(cfg.get("model", "claude-opus-5-5"))
        self.effort = str(cfg.get("effort", "low"))
        self.max_requests = int(cfg.get("max_requests", 100))
        self.max_usd = float(cfg.get("max_usd", 1.0))
        self.image_side = int(cfg.get("image_side", 640))
        self.status = "OFF"  # connection: OFF until first switched on, then AVVIO, ATTIVO, ...
        self.sent = 0
        self.tokens_in = self.tokens_out = 0
        self._q: queue.Queue = queue.Queue(maxsize=4)
        self._lock = threading.Lock()
        self._results: dict = {}
        self._pending: set = set()
        self._client = None
        self._closed = False
        self._thread: threading.Thread | None = None
        if self.on:
            self._start()

    def _start(self) -> None:
        """Nothing goes to the network until the cloud is switched on once."""
        self._client = None  # re-read the credential (the key file may have been added meanwhile)
        self.status = "AVVIO"
        self._thread = threading.Thread(target=self._run, daemon=True, name="cloud")
        self._thread.start()

    @property
    def accepting(self) -> bool:
        """Switched on, connected and within budget: worth preparing a crop."""
        return self.on and self.status == "ATTIVO"

    def set_on(self, on: bool) -> None:
        if on != self.on:
            self.on = on
            print("Cloud Claude:", "acceso dall'iPhone" if on else "spento dall'iPhone (resta il riconoscimento locale)")
        if on and (self._thread is None or not self._thread.is_alive()):
            self._start()  # first time, or again after a missing/wrong key

    # ---------------------------------------------------------- public API
    @property
    def usd(self) -> float:
        p_in, p_out = PRICES.get(self.model, (4.0, 20.0))
        return (self.tokens_in * p_in + self.tokens_out * p_out) / 1e6

    def submit(self, key, image: np.ndarray, kind: str = "vehicle") -> bool:
        """Queue one (already blurred) image. True if queued or already done."""
        if not self.accepting:
            return False
        with self._lock:
            if key in self._pending or key in self._results:
                return True
            if self.sent + len(self._pending) >= self.max_requests or self.usd >= self.max_usd:
                self._set_status("LIMITE")
                return False
        h, w = image.shape[:2]
        k = min(1.0, self.image_side / max(h, w))
        if k < 1.0:
            image = cv2.resize(image, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return False
        try:
            self._q.put_nowait((key, kind, jpg.tobytes()))
        except queue.Full:
            return False  # busy: the caller asks again later
        with self._lock:
            self._pending.add(key)
        return True

    def result(self, key) -> dict | None:
        with self._lock:
            return self._results.get(key)

    def reset(self) -> None:
        """Track ids start again after a reset: forget answers tied to them
        (the host car's answer stays)."""
        with self._lock:
            for k in [k for k in self._results if k[0] != "host"]:
                del self._results[k]
            self._pending = {k for k in self._pending if k[0] == "host"}
            kept = []
            while True:
                try:
                    job = self._q.get_nowait()
                except queue.Empty:
                    break
                if job is not None and job[0][0] == "host":
                    kept.append(job)
            for job in kept:
                self._q.put_nowait(job)

    def state(self) -> dict:
        return {"on": self.on, "st": self.status, "n": self.sent, "usd": round(self.usd, 3)}

    def close(self) -> None:
        self._closed = True
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass

    # -------------------------------------------------------------- worker
    def _set_status(self, s: str) -> None:
        if s != self.status:
            self.status = s
            msg = {"ATTIVO": f"attivo ({self.model}, massimo {self.max_requests} richieste o ${self.max_usd:.2f})",
                   "NO CHIAVE": "nessuna credenziale: metti la chiave API nel file .anthropic_key "
                                "(vedi README), resta solo il riconoscimento locale",
                   "CHIAVE ERRATA": "credenziale rifiutata da Anthropic",
                   "OFFLINE": "nessuna connessione, riprovo tra poco",
                   "LIMITE": "raggiunto il limite di spesa della sessione, uso solo il riconoscimento locale",
                   "ERRORE": "errore, uso solo il riconoscimento locale"}.get(s, s)
            print("Cloud Claude:", msg)

    def _connect(self) -> bool:
        import anthropic
        try:
            if self._client is None:
                self._client = anthropic.Anthropic(api_key=_project_key(), max_retries=2, timeout=40.0)
            self._client.models.list(limit=1)  # checks credentials and network; costs nothing
        except TypeError:  # the SDK found no credentials at all
            self._set_status("NO CHIAVE")
            return False
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
            self._set_status("CHIAVE ERRATA")
            return False
        except anthropic.APIConnectionError:
            self._set_status("OFFLINE")
            return False
        except anthropic.APIError as e:
            log.warning("cloud: %s", e)
            self._set_status("OFFLINE")
            return False
        self._set_status("ATTIVO")
        return True

    def _run(self) -> None:
        try:
            import anthropic  # noqa: F401
        except ImportError:
            self._set_status("ERRORE")
            log.warning("cloud: pacchetto 'anthropic' non installato")
            return
        while not self._closed and not self._connect():
            if self.status in ("NO CHIAVE", "CHIAVE ERRATA"):
                return
            time.sleep(30)  # no network yet: try again
        while not self._closed:
            job = self._q.get()
            if job is None:
                return
            key, kind, jpg = job
            res = self._ask(kind, jpg)
            with self._lock:
                self._pending.discard(key)
                if res is not None:
                    self._results[key] = res
                    if len(self._results) > 500:
                        self._results.pop(next(iter(self._results)))
            if self.status == "OFFLINE":
                while not self._closed and not self._connect():
                    time.sleep(30)

    def _ask(self, kind: str, jpg: bytes) -> dict | None:
        import anthropic
        extra = {}
        if self.model in FALLBACK_MODELS:  # if a safety check declines, another model answers instead
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            resp = self._client.beta.messages.create(
                model=self.model,
                max_tokens=4096,
                system=SYSTEM,
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.standard_b64encode(jpg).decode("ascii")}},
                    {"type": "text", "text": PROMPTS.get(kind, PROMPTS["vehicle"])},
                ]}],
                **extra,
            )
        except anthropic.APIConnectionError:
            self._set_status("OFFLINE")
            return None
        except anthropic.RateLimitError:
            return None  # skip this one; later vehicles will try again
        except anthropic.APIStatusError as e:
            log.warning("cloud: %s", e)
            if e.status_code < 500:  # a request the API will keep refusing: stop asking
                self._set_status("ERRORE")
            return None
        self.sent += 1
        u = resp.usage
        self.tokens_in += (u.input_tokens or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        self.tokens_out += u.output_tokens or 0
        if self.usd >= self.max_usd or self.sent >= self.max_requests:
            self._set_status("LIMITE")
        if resp.stop_reason == "refusal":
            return {"make": ""}
        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except ValueError:
            return {"make": ""}
        out = {k: (str(data.get(k) or "").strip() or None) for k in
               ("make", "model", "generation", "color", "body", "special")}
        try:
            out["confidence"] = round(float(np.clip(float(data.get("confidence", 0)), 0, 1)), 2)
        except (TypeError, ValueError):
            out["confidence"] = None
        if out["make"] and (out["confidence"] or 0) < 0.35:
            out["make"] = out["model"] = out["generation"] = None  # not sure enough to show
        return out
