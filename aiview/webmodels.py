"""Models, runtime and result log for the phone-only benchmark (``aiview.py bench``).

Everything the iPhone needs to run the analysis by itself in Safari is prepared
once into ``web_models/``: ONNX exports of the same models the PC uses (smaller
variants too) and onnxruntime-web, the browser runtime (WebGPU or WebAssembly).
Nothing here is personal data: they are public model weights and code.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB_MODELS = ROOT / "web_models"
ORT_DIR = WEB_MODELS / "ort"

ORT_VERSION = "1.31.1"
ORT_URL = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz"
ORT_SHA512 = "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
ORT_FILES = {  # served name -> content type
    "ort.webgpu.min.mjs": "text/javascript; charset=utf-8",
    "ort-wasm-simd-threaded.jsep.mjs": "text/javascript; charset=utf-8",
    "ort-wasm-simd-threaded.jsep.wasm": "application/wasm",
    "ort-wasm-simd-threaded.asyncify.mjs": "text/javascript; charset=utf-8",
    "ort-wasm-simd-threaded.asyncify.wasm": "application/wasm",
}

# kind: yolo = 80 COCO classes (Ultralytics), plate = licence plates (open-image-models,
# NMS inside the model), clip = image encoder for make/model (MobileCLIP2, 512-d embedding).
# half: fp16 copy of that model (half the download, usually faster on a GPU), same inputs and
# outputs in float32. opt: graph optimisation level the browser must use for that file.
MODELS = [
    {"id": "yolo11n_320", "kind": "yolo", "size": 320, "label": "Oggetti YOLO11 nano 320", "on": True},
    {"id": "yolo11n_320_fp16", "kind": "yolo", "size": 320, "label": "Oggetti YOLO11 nano 320 fp16", "on": True,
     "half": "yolo11n_320"},
    {"id": "yolo11n_640", "kind": "yolo", "size": 640, "label": "Oggetti YOLO11 nano 640", "on": False},
    {"id": "yolo11s_640", "kind": "yolo", "size": 640, "label": "Oggetti YOLO11 small 640 (come il PC)", "on": True},
    {"id": "yolo11s_640_fp16", "kind": "yolo", "size": 640, "label": "Oggetti YOLO11 small 640 fp16", "on": True,
     "half": "yolo11s_640"},
    {"id": "plate_t_384", "kind": "plate", "size": 384, "label": "Targhe tiny 384", "on": True},
    {"id": "plate_t_384_fp16", "kind": "plate", "size": 384, "label": "Targhe tiny 384 fp16", "on": True,
     "half": "plate_t_384"},
    {"id": "plate_t_640", "kind": "plate", "size": 640, "label": "Targhe tiny 640", "on": False},
    {"id": "plate_s_608", "kind": "plate", "size": 608, "label": "Targhe small 608 (come il PC)", "on": True},
    {"id": "plate_s_608_fp16", "kind": "plate", "size": 608, "label": "Targhe small 608 fp16", "on": True,
     "half": "plate_s_608"},
    {"id": "mobileclip2_s0", "kind": "clip", "size": 256, "label": "Marca/modello MobileCLIP2-S0", "on": True},
    # onnxruntime's extended fusions break this fp16 graph ("Tensor type mismatch"): basic level only
    {"id": "mobileclip2_s0_fp16", "kind": "clip", "size": 256, "label": "Marca/modello MobileCLIP2-S0 fp16",
     "on": True, "half": "mobileclip2_s0", "opt": "basic"},
]
PLATES = {"plate_t_384": "yolo-v9-t-384-license-plate-end2end",
          "plate_t_640": "yolo-v9-t-640-license-plate-end2end",
          "plate_s_608": "yolo-v9-s-608-license-plate-end2end"}


def model_path(mid: str) -> Path:
    return WEB_MODELS / f"{mid}.onnx"


def prepare(log=print) -> list[dict]:
    """Export or download whatever is missing; return the manifest for the page."""
    WEB_MODELS.mkdir(exist_ok=True)
    _fetch_ort(log)
    for m in MODELS:
        p = model_path(m["id"])
        if p.exists():
            continue
        t = time.time()
        log(f"Preparo {m['label']}...")
        if m.get("half"):  # its full-precision source comes earlier in MODELS
            _to_fp16(model_path(m["half"]), p)
        elif m["kind"] == "yolo":
            _export_yolo(m["id"], m["size"], p)
        elif m["kind"] == "plate":
            _copy_plate(PLATES[m["id"]], p)
        else:
            _export_clip(p)
        log(f"  pronto: {p.name} ({p.stat().st_size / 1e6:.0f} MB, {time.time() - t:.0f} s)")
    return [{**m, "bytes": model_path(m["id"]).stat().st_size} for m in MODELS]


def _fetch_ort(log) -> None:
    if all((ORT_DIR / f).exists() for f in ORT_FILES):
        return
    log(f"Scarico onnxruntime-web {ORT_VERSION} (circa 35 MB, una volta sola)...")
    with urllib.request.urlopen(ORT_URL, timeout=120) as r:
        data = r.read()
    if base64.b64encode(hashlib.sha512(data).digest()).decode() != ORT_SHA512:
        raise RuntimeError("onnxruntime-web scaricato ma corrotto (hash diverso): riprova")
    ORT_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for name in ORT_FILES:  # only these exact files, never paths taken from the archive
            src = tar.extractfile(f"package/dist/{name}")
            if src is None:
                raise RuntimeError(f"{name} non trovato in onnxruntime-web")
            (ORT_DIR / name).write_bytes(src.read())


def _export_yolo(mid: str, size: int, dst: Path) -> None:
    from ultralytics import YOLO
    name = mid.rsplit("_", 1)[0]
    local = ROOT / f"{name}.pt"
    model = YOLO(str(local) if local.exists() else f"{name}.pt")
    out = model.export(format="onnx", imgsz=size, opset=17, simplify=True, dynamic=False, verbose=False)
    shutil.move(out, dst)


def _copy_plate(name: str, dst: Path) -> None:
    from open_image_models.detection.core.hub import download_model
    shutil.copyfile(download_model(name), dst)


def _to_fp16(src: Path, dst: Path) -> None:
    """Same network with fp16 weights; inputs and outputs stay float32, so the page needs no change."""
    import onnx
    from onnxruntime.transformers import float16
    onnx.save(float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True), str(dst))


def _export_clip(dst: Path) -> None:
    """Image half of MobileCLIP2-S0 (about 11 M parameters, 256x256 RGB in 0..1)."""
    import onnx
    import onnxslim
    import open_clip
    import torch
    from timm.utils.model import reparameterize_model

    model, _, _ = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained="dfndr2b")
    vis = reparameterize_model(model.eval()).visual
    tmp = dst.with_suffix(".tmp.onnx")
    with torch.no_grad():
        torch.onnx.export(vis, torch.zeros(1, 3, 256, 256), str(tmp), opset_version=17,
                          input_names=["image"], output_names=["emb"], dynamo=False)
    onnx.save(onnxslim.slim(onnx.load(str(tmp))), str(dst))
    tmp.unlink()


# ------------------------------------------------------------------ results
EP_NAMES = {"webgpu": "GPU", "webnn": "NPU", "wasm": "CPU"}


def _num(v, fmt: str = ".1f") -> str:
    return format(v, fmt) if isinstance(v, (int, float)) and not isinstance(v, bool) else "?"


def _rows(v) -> list[dict]:
    return [r for r in v if isinstance(r, dict)] if isinstance(v, list) else []


class BenchLog:
    """What the benchmark page sends, one file per page session.

    The page sends its whole report after every test, so that nothing is lost if
    iOS kills it: the session's file is rewritten each time and only the rows not
    seen before are printed.
    """

    def __init__(self, out_dir: Path, log=print):
        self.out_dir = Path(out_dir)
        self.log = log
        self._lock = threading.Lock()
        self._seen: dict[str, dict] = {}  # session -> {"path", "micro", "live", "still"}

    def add(self, rep: dict) -> Path:
        sid = re.sub(r"[^A-Za-z0-9]", "", str(rep.get("sid") or ""))[:16]
        with self._lock:
            seen = self._seen.get(sid) if sid else None
            if seen is None:
                name = sid or datetime.now().strftime("%H%M%S")  # a page without a session id: one file per report
                seen = {"path": self.out_dir / f"bench_{datetime.now():%Y%m%d}_{name}.json",
                        "micro": 0, "live": 0, "still": False}
                if sid:
                    self._seen[sid] = seen
                self._header(rep, seen["path"])
            self.out_dir.mkdir(parents=True, exist_ok=True)
            tmp = seen["path"].with_suffix(".tmp")
            tmp.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, seen["path"])
            still = rep.get("still")
            if isinstance(still, dict) and not seen["still"]:
                seen["still"] = True
                src = "fotocamera" if still.get("cam") else "immagine finta (fotocamera non disponibile)"
                self.log(f"  foto per i test: {src} {still.get('w')}x{still.get('h')}, luminosità {still.get('luma')}")
            micro, live = _rows(rep.get("micro")), _rows(rep.get("live"))
            for r in micro[seen["micro"]:]:
                self.log(self._micro_line(r))
            for r in live[seen["live"]:]:
                self.log(self._live_line(r))
            seen["micro"], seen["live"] = len(micro), len(live)
            return seen["path"]

    def _header(self, rep: dict, path: Path) -> None:
        d = rep.get("device") if isinstance(rep.get("device"), dict) else {}
        gpu = d.get("gpu") if isinstance(d.get("gpu"), dict) else {}
        gpu_txt = " ".join(str(gpu.get(k) or "") for k in ("vendor", "architecture")).strip() or "?"
        self.log("\n=== BENCHMARK iPhone ===")
        self.log(f"{d.get('browser') or '?'} · iOS {d.get('ios') or '?'} · "
                 f"WebGPU {'sì (' + gpu_txt + (', fp16' if d.get('f16') else '') + ')' if d.get('webgpu') else 'no'} · "
                 f"WebNN {'sì' if d.get('webnn') else 'no'} · CPU {d.get('cores')} core, {d.get('threads')} thread")
        self.log(f"  risultati in {path} (aggiornato a ogni test)")

    @staticmethod
    def _micro_line(r: dict) -> str:
        head = f"  {str(r.get('id', '?')):20s} {EP_NAMES.get(r.get('ep'), '?')}"
        if r.get("error"):
            return f"{head}  ERRORE: {r['error']}"
        load = r.get("load")
        extra = f"caricamento {_num(load / 1000 if isinstance(load, (int, float)) else None)} s"
        if isinstance(r.get("dl_ms"), (int, float)) and not r.get("cached"):
            extra += f", download {_num(r['dl_ms'] / 1000)} s"
        note = f"  ! {r['note']}" if r.get("note") else ""
        return (f"{head}  calcolo {_num(r.get('run')):>6} ms  p90 {_num(r.get('run_p90')):>6}  "
                f"totale {_num(r.get('fps')):>5} FPS  {r.get('dets', '?')} oggetti  ({extra}){note}")

    @staticmethod
    def _live_line(r: dict) -> str:
        parts = [str(r.get("det") or "?")]
        if r.get("plate"):
            every = r.get("plate_every")
            parts.append(str(r["plate"]) + (f" ogni {every}" if isinstance(every, int) and every > 1 else ""))
        if r.get("clip"):
            parts.append("marca/modello")
        head = f"  DAL VIVO {' + '.join(parts)} ({EP_NAMES.get(r.get('ep'), '?')}"
        if r.get("error"):
            return f"{head}) -> ERRORE: {r['error']}"
        drop = f", inizio {r['first']} -> fine {r['last']} FPS" if r.get("first") is not None else ""
        note = f"  ! {r['note']}" if r.get("note") else ""
        return f"{head}, {r.get('seconds')} s): {r.get('fps')} FPS medi{drop}{note}"
