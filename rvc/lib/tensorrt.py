"""TensorRT for the Live face swap on Windows + NVIDIA.

onnxruntime-gpu ships a TensorRT execution provider, but the TensorRT runtime
itself comes from the ``tensorrt-cu12-libs`` wheel (``faceswap`` dependency
group, Windows only), which puts ``nvinfer_10.dll`` and friends in
``site-packages/tensorrt_libs``. That folder has to be findable before an
ONNX session is created, the same way ``core.py`` exposes torch's CUDA DLLs.

Measured on an RTX 4060 Laptop with HyperSwap 1C at 720p: about 26 ms per
frame with TensorRT against 35 ms with CUDA, with identical output (same
identity score to four decimals, pixel differences of at most 3/255).

TensorRT compiles each model for the GPU on first use (about 2 minutes);
the engines are cached in ``rvc/models/faceswap/trt_cache`` so later starts
are quick. Engines stay FP32 so the output matches CUDA.

If TensorRT cannot load, onnxruntime drops the whole session to the CPU
rather than to CUDA, so ``live_providers`` only offers TensorRT after its
DLLs have actually loaded. Set ``APPLIO_FACESWAP_TENSORRT=0`` to never use it.
"""

import ctypes
import importlib.util
import os
import sys

IS_WINDOWS = sys.platform == "win32"
DLLS = ("nvinfer_10.dll", "nvinfer_plugin_10.dll", "nvonnxparser_10.dll")
CACHE_DIR = os.path.join("rvc", "models", "faceswap", "trt_cache")

_state = {"dir": None, "ready": None}


def libs_dir():
    """Folder holding the TensorRT DLLs from tensorrt-cu12-libs, or None."""
    try:
        spec = importlib.util.find_spec("tensorrt_libs")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    folder = os.path.dirname(spec.origin)
    return folder if os.path.isdir(folder) else None


def _torch_lib_dir():
    """torch/lib holds the cuBLAS/cuDNN DLLs the TensorRT provider links against."""
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    folder = os.path.join(os.path.dirname(spec.origin), "lib")
    return folder if os.path.isdir(folder) else None


def _add_dll_dir(folder):
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(folder)
        except OSError:
            pass
    path = os.environ.get("PATH", "")
    if folder.lower() not in path.lower():
        os.environ["PATH"] = f"{folder};{path}"


def setup():
    """Make the TensorRT DLLs findable and set engine-cache defaults.

    Call before onnxruntime creates a session. No-op off Windows or when
    tensorrt-cu12-libs is not installed. Returns the DLL folder or None.
    """
    if not IS_WINDOWS:
        return None
    if _state["dir"] is not None:
        return _state["dir"]
    folder = libs_dir()
    if folder is None:
        return None
    _add_dll_dir(folder)
    torch_lib = _torch_lib_dir()
    if torch_lib:
        _add_dll_dir(torch_lib)  # cublas64_12.dll etc., needed by the TensorRT provider
    cache = os.path.abspath(CACHE_DIR)
    os.environ.setdefault("ORT_TENSORRT_ENGINE_CACHE_ENABLE", "1")
    os.environ.setdefault("ORT_TENSORRT_CACHE_PATH", cache)
    os.environ.setdefault("ORT_TENSORRT_TIMING_CACHE_ENABLE", "1")
    os.environ.setdefault("ORT_TENSORRT_TIMING_CACHE_PATH", cache)
    os.environ.setdefault("ORT_TENSORRT_FP16_ENABLE", "0")  # match CUDA's output
    _state["dir"] = folder
    return folder


def available():
    """True when TensorRT can really be used: Windows, the provider is built
    into onnxruntime, and the TensorRT DLLs load. Cached per process."""
    if _state["ready"] is not None:
        return _state["ready"]
    ready = False
    if (
        IS_WINDOWS
        and os.environ.get("APPLIO_FACESWAP_TENSORRT", "1") != "0"
        and setup()
    ):
        try:
            import onnxruntime

            if "TensorrtExecutionProvider" in onnxruntime.get_available_providers():
                for dll in DLLS:
                    ctypes.WinDLL(dll)
                # The provider DLL itself pulls in cuBLAS/cuDNN: loading it proves
                # every dependency resolves, so a session will not drop to CPU.
                capi = os.path.join(os.path.dirname(onnxruntime.__file__), "capi")
                ctypes.WinDLL(os.path.join(capi, "onnxruntime_providers_tensorrt.dll"))
                ready = True
        except (ImportError, OSError):
            ready = False
    _state["ready"] = ready
    return ready


def live_providers(default):
    """Execution providers for the Live face swap: TensorRT with CUDA as
    fallback when TensorRT is usable, otherwise ``[default]`` unchanged."""
    if default == "cuda" and available():
        return ["tensorrt", "cuda"]
    return [default]


def engines_cached():
    """True once a TensorRT engine has been built for this machine."""
    cache = os.environ.get("ORT_TENSORRT_CACHE_PATH", os.path.abspath(CACHE_DIR))
    try:
        return any(name.endswith(".engine") for name in os.listdir(cache))
    except OSError:
        return False
