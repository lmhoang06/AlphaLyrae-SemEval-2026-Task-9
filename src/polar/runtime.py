"""Resolve actual device/precision without initializing models on import."""

from contextlib import nullcontext
import warnings

import torch


def resolve_runtime(device="auto", precision="fp32"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Supported devices are cpu and cuda")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if device.index is not None:
            torch.cuda.set_device(device)
    actual = precision
    if precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        warnings.warn("bf16 unavailable on this device; recording fp32 instead", stacklevel=2)
        actual = "fp32"
    return device, actual


def autocast_context(device, precision):
    return torch.autocast(device.type, dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
