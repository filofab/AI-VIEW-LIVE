"""Core ML models for the native iPhone app (native/App).

Runs in the cloud build on Linux (Core ML export does not run on Windows):

- yolo11n / yolo11s: YOLO11 nano and small, 384 wide x 640 high, with NMS inside the model,
  so Vision on the iPhone returns labelled boxes directly. The upright 720x1280 camera frame
  fits that almost undistorted: the same pixels the PC feeds YOLO for a 16:9 frame (640 on
  the long side, minimal padding), and 40% less work than a 640x640 square
- mobileclip2_s0: MobileCLIP2-S0 image encoder, 256x256, for make/model and colour
- text_bank.json/.bin: text embeddings of the same prompts the PC uses
  (aiview/attributes.py), so the phone only has to encode the image
- labels_it.json: Italian names and groups of the 80 COCO classes (aiview/labels.py)

usage: python native/tools/convert_models.py <output folder>
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLIP_NAME, CLIP_WEIGHTS = "MobileCLIP2-S0", "dfndr2b"


def export_labels(out: Path) -> None:
    from aiview.labels import CLASSES

    data = {coco: [name, group] for coco, (name, group) in CLASSES.items()}
    (out / "labels_it.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def export_yolo(name: str, out: Path) -> None:
    from ultralytics import YOLO

    path = Path(YOLO(f"{name}.pt").export(format="coreml", imgsz=[640, 384], nms=True, conf=0.25, iou=0.5))
    dst = out / f"{name}.mlpackage"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(str(path), str(dst))


def export_clip(out: Path):
    import coremltools as ct
    import open_clip
    import torch
    from open_clip.pretrained import get_pretrained_cfg
    from timm.utils.model import reparameterize_model

    cfg = get_pretrained_cfg(CLIP_NAME, CLIP_WEIGHTS)
    if tuple(cfg.get("mean", ())) != (0.0, 0.0, 0.0) or tuple(cfg.get("std", ())) != (1.0, 1.0, 1.0):
        raise SystemExit(f"{CLIP_NAME}: normalizzazione inattesa {cfg.get('mean')} {cfg.get('std')}")
    model, _, _ = open_clip.create_model_and_transforms(CLIP_NAME, pretrained=CLIP_WEIGHTS)
    model = reparameterize_model(model.eval())
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        traced = torch.jit.trace(model.visual.eval(), x)
    ml = ct.convert(traced, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17,
                    inputs=[ct.ImageType(name="image", shape=x.shape, scale=1 / 255.0,
                                         color_layout=ct.colorlayout.RGB)],
                    outputs=[ct.TensorType(name="embedding")], skip_model_load=True)
    ml.short_description = f"{CLIP_NAME} image encoder (256x256 RGB) -> 512-d embedding"
    ml.save(str(out / "mobileclip2_s0.mlpackage"))
    return model


def export_text_bank(model, out: Path) -> None:
    """Same prompts and averaging as the PC (attributes.Recognizer._load)."""
    import open_clip
    import torch
    from aiview.attributes import COLORS, MODEL_TEMPLATES, _all_models

    tok = open_clip.get_tokenizer(CLIP_NAME)

    def embed(prompts: list[str], templates: list[str]) -> np.ndarray:
        texts = [t.format(p) for p in prompts for t in templates]
        parts = []
        with torch.no_grad():
            for i in range(0, len(texts), 256):
                parts.append(model.encode_text(tok(texts[i:i + 256])).float())
        e = torch.cat(parts)
        e = e / e.norm(dim=-1, keepdim=True)
        e = e.reshape(len(prompts), len(templates), -1).mean(1)
        return (e / e.norm(dim=-1, keepdim=True)).numpy()

    models = _all_models()
    names = [f"{mk} {md}" if not md.startswith(mk) else md for mk, md in models]
    groups = {
        "model": (names, [mk for mk, _ in models], embed(names, MODEL_TEMPLATES)),
        "color": ([it for _, it in COLORS], None, embed([f"a photo of a {c} car." for c, _ in COLORS], ["{}"])),
    }
    meta, blocks, offset = {}, [], 0
    for key, (labels, makes, emb) in groups.items():
        meta[key] = {"labels": labels, "offset": offset, **({"makes": makes} if makes else {})}
        blocks.append(emb.astype("<f4"))
        offset += len(labels)
    matrix = np.concatenate(blocks)
    (out / "text_bank.bin").write_bytes(matrix.tobytes())
    bank = {"dim": int(matrix.shape[1]), "scale": float(model.logit_scale.exp().item()), "groups": meta}
    (out / "text_bank.json").write_text(json.dumps(bank, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "native" / "build" / "models").resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    export_labels(out)
    for name in ("yolo11n", "yolo11s"):
        export_yolo(name, out)
    export_text_bank(export_clip(out), out)
    for p in sorted(out.iterdir()):
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size
        print(f"{p.name:28s} {size / 1e6:7.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
