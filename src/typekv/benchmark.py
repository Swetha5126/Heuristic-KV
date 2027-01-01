"""CPU benchmark helpers for TypeKV tensor encoding and restoration."""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch

from .codec import decode, encode
from .quantizer import quantize_fp16, dequantize_int4


@dataclass(frozen=True)
class BenchmarkResult:
    original_fp16_bytes: int
    packed_int4_bytes: int
    compressed_residual_bytes: int
    metadata_bytes: int
    total_encoded_bytes: int
    memory_reduction: float
    compression_ratio: float
    restoration_correct: bool
    encoding_latency_ms: float
    decoding_latency_ms: float
    repeated_runs: int


def benchmark_tensor(tensor: torch.Tensor, repeated_runs: int = 1,
                     seed: int = 0) -> BenchmarkResult:
    if tensor.dtype is not torch.float16:
        raise TypeError("benchmark_tensor expects a torch.float16 tensor")
    if isinstance(repeated_runs, bool) or not isinstance(repeated_runs, int) or repeated_runs < 1:
        raise ValueError("repeated_runs must be a positive integer")

    encode_ms = 0.0
    decode_ms = 0.0
    encoded = None
    for _ in range(repeated_runs):
        start = time.perf_counter()
        encoded = encode(tensor)
        encode_ms += (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        restored = decode(encoded)
        decode_ms += (time.perf_counter() - start) * 1000

    original = tensor.numel() * tensor.element_size()
    packed = encoded.packed_int4_size_bytes
    residual = encoded.compressed_residual_size_bytes
    metadata = len(encoded.to_bytes()) - packed - residual
    total = packed + residual + metadata
    return BenchmarkResult(
        original_fp16_bytes=original,
        packed_int4_bytes=packed,
        compressed_residual_bytes=residual,
        metadata_bytes=metadata,
        total_encoded_bytes=total,
        memory_reduction=1.0 - (total / original) if original else 1.0,
        compression_ratio=(original / total) if total else 0.0,
        restoration_correct=torch.equal(
            restored.contiguous().view(torch.uint16),
            tensor.contiguous().view(torch.uint16),
        ),
        encoding_latency_ms=encode_ms / repeated_runs,
        decoding_latency_ms=decode_ms / repeated_runs,
        repeated_runs=repeated_runs,
    )