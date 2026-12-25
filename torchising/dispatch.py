import ctypes
from functools import cache
from importlib.util import find_spec
from pathlib import Path
import torch


def resolve(device, dtype):
    if str(device) == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if dtype == torch.float32 and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "mps" and dtype != torch.float32:
        raise ValueError("MPS requires float32. Use CPU for float64.")
    if dev.type not in ("cpu", "mps", "cuda"):
        raise ValueError("expected auto, cpu, cuda or mps")
    return dev


def fallback_reason(dev, dtype, k, size):
    """Say why ``auto`` uses eager PyTorch, and whether an install step fixes it."""
    if size >= 2**31:
        return "tensor too large for the fused kernels", False
    if dev.type == "cpu":
        return "the native extension torchising._native is not built", True
    if dtype != torch.float32:
        return f"the fused {dev.type} kernel supports float32 only", False
    if dev.type == "mps":
        return "this PyTorch build lacks torch.mps.compile_shader", True
    if k > 8192:
        return "the fused CUDA kernel supports widths up to 8192", False
    if not find_spec("triton"):
        return "Triton is not installed", True
    return "the fused CUDA kernel needs compute capability 8 or newer", False


def choose(name, dev, dtype, k, size):
    if name == "torch":
        return name
    fast = "torch"
    if size < 2**31:
        if dev.type == "cpu" and find_spec("torchising._native"):
            fast = "native"
        if (
            dtype == torch.float32
            and dev.type == "mps"
            and hasattr(torch.mps, "compile_shader")
        ):
            fast = "metal"
        if (
            dev.type == "cuda"
            and dtype == torch.float32
            and k <= 8192
            and find_spec("triton")
            and torch.cuda.get_device_capability(dev)[0] >= 8
        ):
            fast = "triton"
    if name not in ("auto", fast):
        raise ValueError(
            f"{name} unavailable for this device, dtype or shape. Try backend='auto'."
        )
    return fast


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


@cache
def cpu(dtype):
    from . import _native

    lib = ctypes.CDLL(_native.__file__)
    fn = lib.anneal if dtype == torch.float32 else lib.anneal64
    fn.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 7
    fn.restype = None
    return fn


@cache
def metal():
    loop = Path(__file__).with_name("loop.h").read_text()
    return torch.mps.compile_shader(
        """
#include <metal_stdlib>
using namespace metal;
#define GLOBAL device
#define REAL float
#define EXP metal::exp
kernel void anneal(device float *x, device float *z, device const float *a,
 device const float *w, device int *ids, device const float *u,
 device const float *temp, device int *counts,
 constant int &N, constant int &K, constant int &R, constant int &S,
 constant int &sign, constant int &low, uint p [[thread_position_in_grid]]) {
"""
        + loop
        + "}"
    ).anneal


COOP_LIMIT = 4096


def metal_coop(k):
    size = next(limit for limit in (64, 256, 1024, 4096) if k <= limit)
    return _metal_coop_bucket(size)


@cache
def _metal_coop_bucket(size):
    source = Path(__file__).with_name("coop.h").read_text()
    source = source.replace(
        "threadgroup float sh[4096];", f"threadgroup float sh[{size}];"
    )
    return torch.mps.compile_shader(source).anneal


def coop_group(k, groups):
    if k <= 64 or groups >= 256:
        return 32
    if k >= 256:
        return 256
    return 128
