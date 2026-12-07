"""Benchmark side on the PC: the model list for the page and the result log."""

import json

import numpy as np
import pytest

from aiview import webmodels
from aiview.webmodels import MODELS, BenchLog


def test_half_precision_models_come_after_their_source():
    ids = [m["id"] for m in MODELS]
    assert len(ids) == len(set(ids))
    for m in MODELS:
        if m.get("half"):
            assert m["half"] in ids[:ids.index(m["id"])], m["id"]
            src = next(x for x in MODELS if x["id"] == m["half"])
            assert (m["kind"], m["size"]) == (src["kind"], src["size"])


def test_fp16_copy_keeps_float32_inputs_and_outputs(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxruntime.transformers.float16")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.standard_normal((4, 3, 3, 3)).astype(np.float32), "w")
    graph = helper.make_graph([helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])], "tiny",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])], [w])
    src, dst = tmp_path / "a.onnx", tmp_path / "a_fp16.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(src))
    webmodels._to_fp16(src, dst)

    m = onnx.load(str(dst))
    assert m.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert m.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert {t.data_type for t in m.graph.initializer} == {TensorProto.FLOAT16}
    x = rng.random((1, 3, 8, 8), dtype=np.float32)
    a, b = (ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0] for p in (src, dst))
    assert np.allclose(a, b, atol=0.02)


def _report(micro=(), live=(), sid="ab/c 12"):
    return {"sid": sid, "device": {"browser": "Chrome 158", "ios": "27.2.1", "webgpu": True, "gpu": {"vendor": "apple"},
                                   "f16": True, "webnn": False, "cores": 4, "threads": 4},
            "still": {"cam": True, "w": 1280, "h": 720, "luma": 90},
            "micro": list(micro), "live": list(live)}


ROW_A = {"id": "yolo11n_320", "ep": "webgpu", "run": 20.5, "run_p90": 25.0, "fps": 30.1, "dets": 7, "load": 900}
ROW_B = {"id": "yolo11n_320_fp16", "ep": "webnn", "error": "non supportato"}
LIVE = {"det": "yolo11n_320", "plate": "plate_t_384", "plate_every": 2, "clip": "mobileclip2_s0", "ep": "webgpu",
        "seconds": 300.0, "fps": 9.4, "first": 10.2, "last": 8.8}


def test_one_file_per_page_session_and_each_row_printed_once(tmp_path):
    out = []
    log = BenchLog(tmp_path, log=out.append)
    p1 = log.add(_report([ROW_A]))
    assert p1.parent == tmp_path and p1.name.startswith("bench_") and p1.name.endswith("_abc12.json")
    first = "\n".join(out)
    assert "=== BENCHMARK iPhone ===" in first and "yolo11n_320" in first and "fotocamera 1280x720" in first

    out.clear()
    p2 = log.add(_report([ROW_A, ROW_B], [LIVE]))
    assert p2 == p1 and len(list(tmp_path.iterdir())) == 1
    assert json.loads(p1.read_text(encoding="utf-8"))["micro"] == [ROW_A, ROW_B]
    text = "\n".join(out)
    assert "BENCHMARK" not in text and "fotocamera" not in text
    assert "20.5" not in text and "NPU  ERRORE: non supportato" in text
    assert "DAL VIVO yolo11n_320 + plate_t_384 ogni 2 + marca/modello (GPU, 300.0 s): 9.4 FPS medi" in text

    out.clear()
    log.add(_report([ROW_A, ROW_B], [LIVE]))  # sent again with nothing new: silent
    assert out == []
    log.add(_report([ROW_A], sid="other"))  # a new page session gets its own file
    assert len(list(tmp_path.iterdir())) == 2


def test_bad_reports_do_not_break_the_log(tmp_path):
    out = []
    log = BenchLog(tmp_path, log=out.append)
    for rep in ({}, {"sid": 5, "device": [], "micro": "x", "live": [1, None, {"fps": "fast"}]},
                {"sid": "../../etc", "micro": [{"id": "x", "ep": "webgpu", "run": "fast", "load": None}]}):
        path = log.add(rep)
        assert path.parent == tmp_path and path.exists()
    assert all(p.parent == tmp_path for p in tmp_path.iterdir())
    assert any("calcolo      ? ms" in line for line in out)
