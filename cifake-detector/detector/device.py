"""Device selection + mixed-precision context that works on CUDA, Apple Silicon (MPS) and CPU."""
from __future__ import annotations

import contextlib

import torch


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(dev: torch.device, enabled: bool):
    """bf16 on CPU (oneDNN/AMX) and bf16-capable GPUs, fp16 on MPS; no-op when disabled."""
    if not enabled:
        return contextlib.nullcontext()
    if dev.type == "cpu":
        return torch.autocast("cpu", dtype=torch.bfloat16)
    if dev.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    if dev.type == "mps":
        return torch.autocast("mps", dtype=torch.float16)
    return contextlib.nullcontext()


def sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()
