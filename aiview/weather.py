"""Current weather from Open-Meteo (free, no account) for the HUD.

Only a rounded position is sent (2 decimals, about 1 km), at most every
``every_s`` seconds or when the car has moved more than ~5 km.
"""

from __future__ import annotations

import json
import logging
import math
import ssl
import threading
import time
import urllib.request

log = logging.getLogger(__name__)

URL = ("https://api.open-meteo.com/v1/forecast?latitude={lat:.2f}&longitude={lon:.2f}"
       "&current=temperature_2m,weather_code,is_day&daily=precipitation_probability_max"
       "&forecast_days=1&timezone=auto")

# WMO weather codes -> short Italian text
SKY = {0: "SERENO", 1: "POCO NUVOLOSO", 2: "NUVOLOSO", 3: "COPERTO", 45: "NEBBIA", 48: "NEBBIA",
       51: "PIOVIGGINE", 53: "PIOVIGGINE", 55: "PIOVIGGINE", 56: "PIOVIGGINE GELATA",
       57: "PIOVIGGINE GELATA", 61: "PIOGGIA DEBOLE", 63: "PIOGGIA", 65: "PIOGGIA FORTE",
       66: "PIOGGIA GELATA", 67: "PIOGGIA GELATA", 71: "NEVE DEBOLE", 73: "NEVE", 75: "NEVE FORTE",
       77: "NEVISCHIO", 80: "ROVESCI", 81: "ROVESCI", 82: "ROVESCI FORTI", 85: "NEVE", 86: "NEVE FORTE",
       95: "TEMPORALE", 96: "TEMPORALE", 99: "TEMPORALE"}


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def parse(js: dict) -> dict:
    cur = js.get("current") or {}
    daily = js.get("daily") or {}
    rain = (daily.get("precipitation_probability_max") or [None])[0]
    code = cur.get("weather_code")
    return {"temp": cur.get("temperature_2m"), "sky": SKY.get(code, "—") if code is not None else "—",
            "rain": rain, "day": bool(cur.get("is_day", 1))}


class Weather:
    def __init__(self, enabled: bool = True, every_s: float = 900.0):
        self.enabled = enabled
        self.every_s = every_s
        self.data: dict | None = None
        self.error: str | None = None
        self._last: tuple[float, float, float] | None = None  # lat, lon, time
        self._busy = False

    def update(self, lat: float | None, lon: float | None) -> None:
        """Call often; fetches in the background only when needed."""
        if not self.enabled or lat is None or lon is None or self._busy:
            return
        now = time.monotonic()
        if self._last is not None:
            plat, plon, pt = self._last
            moved_km = math.hypot((lat - plat) * 111.0, (lon - plon) * 111.0 * math.cos(math.radians(lat)))
            retry = self.every_s if self.data is not None else 60.0
            if now - pt < retry and moved_km < 5.0:
                return
        self._last = (lat, lon, now)
        self._busy = True
        threading.Thread(target=self._fetch, args=(round(lat, 2), round(lon, 2)), daemon=True).start()

    def _fetch(self, lat: float, lon: float) -> None:
        try:
            with urllib.request.urlopen(URL.format(lat=lat, lon=lon), timeout=10,
                                        context=_ssl_context()) as r:
                self.data = parse(json.loads(r.read()))
                self.error = None
        except Exception as e:  # noqa: BLE001
            self.error = str(e)
            log.info("meteo non disponibile: %s", e)
        finally:
            self._busy = False
