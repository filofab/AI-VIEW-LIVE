"""Scene bookkeeping (no models needed): stable classes, gallery and counters
across resets, phone payload, and the cloud answer handling."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aiview.cloud import CloudRecognizer  # noqa: E402
from aiview.detector import Detection  # noqa: E402
from aiview.scene import Scene, Track  # noqa: E402
from aiview.speed import SpeedConfig, SpeedEstimator  # noqa: E402

W, H = 1280, 720


def _scene(cloud=None):
    return Scene(SpeedEstimator(SpeedConfig.from_dict({}, {})), recognizer=None, cloud=cloud)


def _frame(v=90):
    img = np.full((H, W, 3), v, np.uint8)
    img[::8] = 200  # some texture
    return img


def _car(tid, name="car", x=400, y=300, w=300, h=200, conf=0.8):
    return Detection(x, y, x + w, y + h, name, conf, tid)


def _run(scene, dets_per_frame, t0=0.0):
    f = _frame()
    for i, dets in enumerate(dets_per_frame):
        scene.update(t0 + i / 30, f, f, dets)


def test_class_vote_ignores_flicker():
    tr = Track(1, "bus", 0.0, "00:00:00")
    for i in range(30):
        tr.vote("bus" if i % 3 else "truck", 0.8)  # one frame in three says truck
    assert tr.name == "bus"
    for _ in range(40):
        tr.vote("truck", 0.8)  # really a truck after all
    assert tr.name == "truck"


def test_flicker_keeps_one_track_and_one_gallery_entry():
    sc = _scene()
    frames = [[_car(4, "bus" if i % 2 else "truck")] for i in range(40)]
    _run(sc, frames)
    assert len(sc.tracks) == 1
    assert len(sc.gallery) == 1
    assert sc.counters()["veh"] == 1


def test_gallery_and_counters_survive_reset():
    sc = _scene()
    _run(sc, [[_car(1)] for _ in range(20)])
    assert len(sc.gallery) == 1 and sc.counters()["veh"] == 1
    v = sc.gallery_version
    sc.reset()  # phone reloaded the page: tracker ids start again from 1
    assert not sc.tracks and len(sc.gallery) == 1 and sc.gallery_version == v
    _run(sc, [[_car(1, x=100)] for _ in range(20)], t0=10.0)
    assert sc.counters()["veh"] == 2  # same id, new vehicle: counted
    assert len(sc.gallery) == 2
    ids = [g["id"] for g in sc.gallery_list()]
    assert ids == sorted(ids, reverse=True) and all(sc.crop(i)[:2] == bytes([0xFF, 0xD8]) for i in ids)


def test_gallery_keeps_last_n():
    sc = _scene()
    sc.gallery_size = 3
    t = 0.0
    for tid in range(1, 6):
        _run(sc, [[_car(tid)] for _ in range(8)], t0=t)
        t += 5.0  # previous track expires
    assert [g["id"] for g in sc.gallery_list()] == [5, 4, 3]
    assert sc.crop(1) is None and sc.crop(5) is not None


def test_state_is_normalised_and_uses_track_class():
    sc = _scene()
    frames = [[_car(2, "truck" if i == 9 else "car"), Detection(10, 10, 50, 90, "person", 0.7, 3)]
              for i in range(10)]
    _run(sc, frames)
    st = sc.state()
    car = next(o for o in st["objs"] if o["id"] == 2)
    assert car["c"] == "car" and car["g"] == "vehicle" and car["card"]["title"] == "AUTO"
    assert car["b"] == pytest.approx([400 / W, 300 / H, 700 / W, 500 / H], abs=1e-3)
    person = next(o for o in st["objs"] if o["id"] == 3)
    assert person["g"] == "person" and "card" not in person
    assert st["cnt"]["ppl"] == 1 and st["cnt"]["veh"] == 1


class _FakeCloud:
    accepting = True

    def __init__(self):
        self.asked, self.answers = [], {}

    def submit(self, key, image, kind="vehicle"):
        self.asked.append((key, kind, image.shape))
        return True

    def result(self, key):
        return self.answers.get(key)

    def reset(self):
        self.answers = {k: v for k, v in self.answers.items() if k[0] == "host"}


def test_cloud_answer_replaces_local_title():
    cloud = _FakeCloud()
    sc = _scene(cloud)
    big = [[_car(5, w=500, h=330)] for _ in range(10)]  # tall enough to be worth a cloud request
    _run(sc, big)
    assert [a[1] for a in cloud.asked] == ["vehicle"]
    key = cloud.asked[0][0]
    cloud.answers[key] = {"make": "Fiat", "model": "Panda", "generation": "3ª serie", "color": "BIANCO",
                          "body": "UTILITARIA", "special": None, "confidence": 0.82}
    _run(sc, big, t0=1.0)
    card = sc.card(sc.tracks[5])
    assert card["title"] == "FIAT PANDA" and card["sub"] == "3ª SERIE" and card["src"] == "CLOUD"
    assert card["color"] == "BIANCO" and sc.counters()["id"] == 1


# ----------------------------------------------------------------- cloud
def _fake_response(text, stop="end_turn", tin=700, tout=300):
    usage = types.SimpleNamespace(input_tokens=tin, output_tokens=tout, cache_creation_input_tokens=0)
    return types.SimpleNamespace(stop_reason=stop, usage=usage,
                                 content=[types.SimpleNamespace(type="thinking", thinking=""),
                                          types.SimpleNamespace(type="text", text=text)])


class _FakeClient:
    def __init__(self, responses):
        self.calls = []
        self._responses = list(responses)
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return self._responses.pop(0)


def _cloud(responses, **cfg):
    c = CloudRecognizer({"enabled": False, **cfg})  # no thread, no network
    c._client = _FakeClient(responses)
    c.on, c.status = True, "ATTIVO"
    return c


def test_cloud_off_by_default():
    c = CloudRecognizer({})
    assert c.status == "OFF" and not c.submit(("veh", 1, 1), np.zeros((50, 50, 3), np.uint8))


def test_cloud_parses_answer_and_counts_spend():
    good = ('{"make":"Volkswagen","model":"Golf","generation":"8ª serie","color":"grigio","body":"berlina",'
            '"special":"","confidence":0.9}')
    c = _cloud([_fake_response(good), _fake_response('{"make":"Fiat","model":"Tipo","generation":"",'
                                                     '"color":"","body":"","special":"","confidence":0.2}'),
                _fake_response("", stop="refusal")])
    r = c._ask("vehicle", b"jpg")
    assert r["make"] == "Volkswagen" and r["special"] is None and r["confidence"] == 0.9
    kw = c._client.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["fallbacks"] == "default"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["messages"][0]["content"][0]["type"] == "image"
    assert c._ask("vehicle", b"jpg")["make"] is None  # too unsure: shown as unknown
    assert c._ask("vehicle", b"jpg") == {"make": ""}   # declined: nothing shown
    assert c.sent == 3 and c.usd == pytest.approx(3 * (700 * 4 + 300 * 20) / 1e6)


def test_cloud_stops_at_budget():
    c = _cloud([], max_requests=2)
    img = np.zeros((100, 200, 3), np.uint8)
    assert c.submit(("veh", 1, 1), img) and c.submit(("veh", 1, 2), img)
    assert c.submit(("veh", 1, 1), img)  # already queued: fine, not sent twice
    assert not c.submit(("veh", 1, 3), img) and c.status == "LIMITE"


def test_cloud_reset_keeps_host_answer():
    c = _cloud([])
    c._results = {("veh", 1, 4): {"make": "X"}, ("host", 0): {"make": "Y"}}
    c.reset()
    assert c.result(("veh", 1, 4)) is None and c.result(("host", 0)) == {"make": "Y"}


def test_cloud_button_switches_sending(monkeypatch):
    started = []
    monkeypatch.setattr(CloudRecognizer, "_start", lambda self: started.append(1))
    c = CloudRecognizer({"enabled": False})
    img = np.zeros((100, 200, 3), np.uint8)
    assert c.state() == {"on": False, "st": "OFF", "n": 0, "usd": 0.0} and not started  # no network at all
    c.set_on(True)
    assert c.on and started == [1]  # connection starts on first switch-on
    c.status = "ATTIVO"
    assert c.submit(("veh", 1, 1), img)
    c.set_on(False)
    assert not c.accepting and not c.submit(("veh", 1, 2), img) and c.state()["on"] is False


def test_scene_skips_cloud_when_switched_off():
    cloud = _FakeCloud()
    cloud.accepting = False
    sc = _scene(cloud)
    _run(sc, [[_car(5, w=500, h=330)] for _ in range(10)])
    assert cloud.asked == []
    cloud.accepting = True  # switched on later: the car on screen is still asked about
    _run(sc, [[_car(5, w=500, h=330)] for _ in range(3)], t0=1.0)
    assert [a[1] for a in cloud.asked] == ["vehicle"]
