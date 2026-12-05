"""TensorRT provider choice for the Live face swap (rvc/lib/tensorrt.py)."""

import subprocess
import sys
import textwrap

import pytest

from rvc.lib import tensorrt


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(tensorrt, "_state", {"dir": None, "ready": None})


def test_off_windows_keeps_the_default(monkeypatch):
    monkeypatch.setattr(tensorrt, "IS_WINDOWS", False)
    assert tensorrt.setup() is None
    assert tensorrt.live_providers("cuda") == ["cuda"]
    assert tensorrt.live_providers("coreml") == ["coreml"]


def test_without_tensorrt_libs_keeps_cuda(monkeypatch):
    monkeypatch.setattr(tensorrt, "IS_WINDOWS", True)
    monkeypatch.setattr(tensorrt, "libs_dir", lambda: None)
    assert tensorrt.live_providers("cuda") == ["cuda"]


def test_only_cuda_default_is_upgraded(monkeypatch):
    monkeypatch.setattr(tensorrt, "available", lambda: True)
    assert tensorrt.live_providers("cuda") == ["tensorrt", "cuda"]
    assert tensorrt.live_providers("dml") == ["dml"]
    assert tensorrt.live_providers("cpu") == ["cpu"]


def test_dll_load_failure_keeps_cuda(monkeypatch, tmp_path):
    """A provider that is listed but whose DLLs do not load must not be used:
    onnxruntime would fall back to the CPU, not to CUDA."""
    ort = pytest.importorskip("onnxruntime")  # import before patching anything
    monkeypatch.setattr(tensorrt, "IS_WINDOWS", True)
    monkeypatch.setattr(tensorrt, "libs_dir", lambda: str(tmp_path))
    monkeypatch.setattr(tensorrt, "_add_dll_dir", lambda folder: None)
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider"],
    )

    def fail(name):
        raise OSError(f"cannot load {name}")

    monkeypatch.setattr(tensorrt.ctypes, "WinDLL", fail, raising=False)
    assert tensorrt.live_providers("cuda") == ["cuda"]


def test_opt_out(monkeypatch):
    monkeypatch.setattr(tensorrt, "IS_WINDOWS", True)
    monkeypatch.setenv("APPLIO_FACESWAP_TENSORRT", "0")
    assert tensorrt.live_providers("cuda") == ["cuda"]


def test_setup_keeps_fp32_and_caches_engines(monkeypatch, tmp_path):
    monkeypatch.setattr(tensorrt, "IS_WINDOWS", True)
    monkeypatch.setattr(tensorrt, "libs_dir", lambda: str(tmp_path))
    monkeypatch.setattr(tensorrt, "_add_dll_dir", lambda folder: None)
    for key in (
        "ORT_TENSORRT_FP16_ENABLE",
        "ORT_TENSORRT_ENGINE_CACHE_ENABLE",
        "ORT_TENSORRT_CACHE_PATH",
    ):
        monkeypatch.delenv(key, raising=False)
    assert tensorrt.setup() == str(tmp_path)
    assert tensorrt.os.environ["ORT_TENSORRT_FP16_ENABLE"] == "0"
    assert tensorrt.os.environ["ORT_TENSORRT_ENGINE_CACHE_ENABLE"] == "1"
    assert tensorrt.os.environ["ORT_TENSORRT_CACHE_PATH"].endswith("trt_cache")


_SESSION = textwrap.dedent(
    """
    from rvc.lib import tensorrt
    assert tensorrt.available(), "TensorRT DLLs did not load"
    import numpy as np, onnxruntime as ort
    from onnx import helper, TensorProto
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])
    node = helper.make_node("Relu", ["x"], ["y"])
    model = helper.make_model(helper.make_graph([node], "g", [x], [y]), opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    s = ort.InferenceSession(model.SerializeToString(), providers=["TensorrtExecutionProvider", "CUDAExecutionProvider"])
    s.run(None, {"x": np.ones((1, 3, 8, 8), np.float32)})
    print("PROVIDERS", s.get_providers()[0])
    """
)


@pytest.mark.skipif(
    sys.platform != "win32" or tensorrt.libs_dir() is None,
    reason="Windows with tensorrt-cu12-libs installed only",
)
def test_tensorrt_session_opens(tmp_path):
    env = dict(__import__("os").environ, ORT_TENSORRT_CACHE_PATH=str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-c", _SESSION],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=600,
        env=env,
    )
    assert "PROVIDERS TensorrtExecutionProvider" in result.stdout, result.stderr[-2000:]
