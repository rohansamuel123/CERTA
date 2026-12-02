"""Optional C++ and CUDA backends through independent C ABI libraries."""

import ctypes as ffi
import functools
import os
from pathlib import Path
import sys

import numpy as np


P, I, D = ffi.c_void_p, ffi.c_int, ffi.c_double
U64, F = ffi.c_uint64, ffi.c_float


class Csr(ffi.Structure):
    _fields_ = [("rows", P), ("cols", P), ("data", P)]


class CudaDevice(ffi.Structure):
    _fields_ = [("name", ffi.c_char * 256), ("free_bytes", U64), ("total_bytes", U64),
                ("major", I), ("minor", I)]


class CudaDiagnostics(ffi.Structure):
    _fields_ = [(key, D) for key in ("primal_objective", "dual_objective",
                                   "primal_residual_norm", "dual_residual_norm")]


class CUDAError(RuntimeError):
    """The optional native CUDA backend failed a runtime operation."""


def pointer(array):
    return array.ctypes.data


def csr(matrix):
    if matrix.indices.dtype != np.int32 or matrix.indptr.dtype != np.int32:
        raise RuntimeError("Native CSR requires 32-bit sparse indices")
    return Csr(pointer(matrix.indptr), pointer(matrix.indices), pointer(matrix.data))


def _load(stem):
    suffix = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")
    path = Path(__file__).parent / (stem + suffix)
    if not path.is_file():
        raise FileNotFoundError(f"Native build artifact is missing: {path.name}")
    return ffi.CDLL(str(path))


def _signature(lib, name, args, result):
    export = getattr(lib, name)
    export.argtypes, export.restype = args, result


@functools.lru_cache(maxsize=1)
def library():
    try:
        lib = _load("certa_native")
        _signature(lib, "certa_cpu", [Csr, Csr, I, I, *([P] * 7), I, I, D, D, I, I], I)
        return lib
    except (OSError, AttributeError):
        return None


@functools.lru_cache(maxsize=1)
def _cuda_library():
    # Handles must stay alive for the lifetime of the loaded Windows library.
    directories = []
    if os.name == "nt":
        toolkit = os.environ.get("CUDA_PATH")
        paths = [os.environ.get("CERTA_CUDA_DLL_DIR"),
                 str(Path(toolkit) / "bin" / "x64") if toolkit else None,
                 str(Path(toolkit) / "bin") if toolkit else None]
        for path in dict.fromkeys(paths):
            if path and Path(path).is_absolute() and Path(path).is_dir():
                try:
                    directories.append(os.add_dll_directory(path))
                except OSError:
                    continue
    try:
        lib = _load("certa_cuda_native")
        _signature(lib, "certa_cuda_query", [P], I)
        _signature(lib, "certa_cuda_create", [Csr, Csr, I, I, P, P, P, P, I, P, P], P)
        _signature(lib, "certa_cuda_error", [], ffi.c_char_p)
        _signature(lib, "certa_cuda_destroy", [P], None)
        _signature(lib, "certa_cuda_step", [P, I, I, D, D, I, P], I)
        _signature(lib, "certa_cuda_snapshot", [P, P, P, P, P, P, I, P, P, P], I)
    except (OSError, AttributeError) as error:
        return None, f"CUDA library or dependencies unavailable: {error}", directories
    return lib, None, directories


def _cuda_error(lib):
    error = lib.certa_cuda_error()
    return error.decode(errors="replace") if error else "Unknown CUDA error"


def _probe_cuda():
    lib, reason, _ = _cuda_library()
    if lib is None:
        return None, None, reason
    device = CudaDevice()
    if lib.certa_cuda_query(ffi.byref(device)) != 0:
        return None, None, _cuda_error(lib)
    return lib, {"name": device.name.decode(errors="replace"),
                 "free_bytes": device.free_bytes, "total_bytes": device.total_bytes,
                 "compute_capability": f"{device.major}.{device.minor}"}, None


def cuda_runtime_info():
    _, device, reason = _probe_cuda()
    return {"available": device is not None, "device": device, "reason": reason}


class CPU:
    def __init__(self, lib):
        self.lib = lib

    def advance(self, a, at, b, c, x, y, bar, ax, ay, samples, count, tau, sigma, average):
        return self.lib.certa_cpu(csr(a), csr(at), *a.shape, *map(pointer, (b, c, x, y, bar, ax, ay)),
                                  samples, count, tau, sigma, average, x.dtype == np.float32)


class CUDA:
    def __init__(self, lib, device):
        self.lib, self.device = lib, device

    def bind(self, a, at, b, c, x, y):
        return CUDAState(self.lib, a, at, b, c, x, y)


class CUDAState:
    def __init__(self, lib, a, at, b, c, x, y):
        self.lib = lib
        self.state = None
        allocated, upload = U64(), F()
        try:
            sparse_inputs = csr(a), csr(at)
        except RuntimeError as error:
            raise CUDAError(str(error)) from error
        self.state = self.lib.certa_cuda_create(
            *sparse_inputs, *a.shape, *map(pointer, (b, c, x, y)), x.dtype == np.float32,
            ffi.byref(allocated), ffi.byref(upload))
        if not self.state:
            raise CUDAError(_cuda_error(self.lib))
        self.allocated_bytes, self.upload_ms = allocated.value, upload.value
        self.kernel_ms = self.diagnostic_ms = self.download_ms = 0.0

    def close(self):
        state, self.state = getattr(self, "state", None), None
        if state:
            self.lib.certa_cuda_destroy(state)

    def __del__(self):
        self.close()

    def step(self, samples, count, tau, sigma, average):
        ms = F()
        value = self.lib.certa_cuda_step(self.state, samples, count, tau, sigma, average, ffi.byref(ms))
        if value < 0:
            raise CUDAError(_cuda_error(self.lib))
        self.kernel_ms += ms.value
        return value

    def snapshot(self, x, y, bar, ax, ay, samples):
        diagnostics, computation, download = CudaDiagnostics(), F(), F()
        value = self.lib.certa_cuda_snapshot(
            self.state, pointer(x), pointer(y), pointer(bar) if bar is not None else None,
            pointer(ax), pointer(ay), samples, ffi.byref(diagnostics),
            ffi.byref(computation), ffi.byref(download))
        if value != 0:
            raise CUDAError(_cuda_error(self.lib))
        self.diagnostic_ms += computation.value
        self.download_ms += download.value
        return {key: getattr(diagnostics, key) for key, _ in diagnostics._fields_}


def capabilities():
    return {"python": True, "native_cpu": library() is not None,
            "cuda": cuda_runtime_info()["available"]}


def select_backend(request):
    if request == "python":
        return "python-cpu", None, None
    gpu_reason = None
    if request in {"auto", "cuda"}:
        gpu, device, gpu_reason = _probe_cuda()
        if gpu is not None:
            return "cuda", CUDA(gpu, device), None
    fallback = gpu_reason if request == "cuda" else None
    lib = library()
    if lib is not None:
        return "native-cpu", CPU(lib), fallback
    return "python-cpu", None, fallback or "Native library unavailable"

