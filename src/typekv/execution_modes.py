"""Fast approximate and exact reversible KV execution modes."""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch

from .codec import decode, encode
from .quantizer import QuantizedTensor, dequantize_int4


@dataclass(frozen=True)
class ExecutionResult:
    tensor: torch.Tensor
    mode: str
    approximate: bool
    exact_restored: bool
    latency_ms: float


def fast_mode(tensor: torch.Tensor) -> ExecutionResult:
    start = time.perf_counter()
    encoded = encode(tensor)
    quantized = QuantizedTensor(encoded.packed_int4, encoded.scale, encoded.shape)
    result = dequantize_int4(quantized)
    return ExecutionResult(result, "FAST", True, False,
                           (time.perf_counter() - start) * 1000)


def exact_mode(tensor: torch.Tensor) -> ExecutionResult:
    start = time.perf_counter()
    encoded = encode(tensor)
    result = decode(encoded)
    return ExecutionResult(result, "EXACT", False, True,
                           (time.perf_counter() - start) * 1000)


def execute(tensor: torch.Tensor, mode: str = "exact") -> ExecutionResult:
    if mode.lower() == "fast":
        return fast_mode(tensor)
    if mode.lower() == "exact":
        return exact_mode(tensor)
    raise ValueError("mode must be 'fast' or 'exact'")
