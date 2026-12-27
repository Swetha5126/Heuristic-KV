"""Signed INT4 quantization helpers for FP16 tensors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class QuantizedTensor:
    """Packed INT4 values and the metadata needed to dequantize them."""

    packed_values: bytes
    scale: float
    shape: tuple[int, ...]

    @property
    def numel(self) -> int:
        """Number of quantized values represented by this object."""
        return math.prod(self.shape)


def pack_int4(values: torch.Tensor | Sequence[int] | np.ndarray) -> bytes:
    """Pack signed INT4 values into bytes, placing the first value low.

    When the number of values is odd, the unused high nibble is zero.
    """
    tensor = torch.as_tensor(values)
    if tensor.numel() == 0:
        return b""
    if tensor.dtype not in {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }:
        raise TypeError("INT4 values must have an integer dtype")

    codes = tensor.detach().to(device="cpu", dtype=torch.int16).reshape(-1)
    if bool(((codes < -8) | (codes > 7)).any()):
        raise ValueError("INT4 values must be in the range [-8, 7]")

    unsigned = codes.numpy().astype(np.uint8) & 0x0F
    packed = np.zeros((unsigned.size + 1) // 2, dtype=np.uint8)
    packed[:] = unsigned[::2]
    if unsigned.size > 1:
        packed[: unsigned.size // 2] |= unsigned[1::2] << 4
    return packed.tobytes()


def unpack_int4(packed: bytes | bytearray | memoryview, count: int) -> torch.Tensor:
    """Unpack ``count`` signed INT4 values from low-nibble-first bytes."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if not isinstance(packed, (bytes, bytearray, memoryview)):
        raise TypeError("packed values must be bytes-like")
    packed_bytes = bytes(packed)

    expected_size = (count + 1) // 2
    if len(packed_bytes) != expected_size:
        raise ValueError(
            f"expected {expected_size} packed bytes for {count} values, "
            f"got {len(packed_bytes)}"
        )
    if count == 0:
        return torch.empty(0, dtype=torch.int8)

    packed_array = np.frombuffer(packed_bytes, dtype=np.uint8)
    nibbles = np.empty(count, dtype=np.uint8)
    nibbles[::2] = packed_array & 0x0F
    if count > 1:
        nibbles[1::2] = packed_array[: count // 2] >> 4
    signed = nibbles.astype(np.int8)
    signed[signed >= 8] -= 16
    return torch.from_numpy(signed.copy())


def quantize_fp16(tensor: torch.Tensor) -> QuantizedTensor:
    """Quantize an FP16 tensor using one symmetric scale and signed INT4.

    Non-finite values are mapped to zero for the approximate INT4
    representation. A reversible codec can preserve their original bits in
    its residual. The input shape is retained in the returned metadata.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("tensor must be a torch.Tensor")
    if tensor.dtype is not torch.float16:
        raise TypeError("quantize_fp16 expects a torch.float16 tensor")

    values = tensor.detach().to(device="cpu").contiguous().reshape(-1).float()
    shape = tuple(tensor.shape)
    if values.numel() == 0:
        return QuantizedTensor(b"", 1.0, shape)

    finite_values = torch.where(torch.isfinite(values), values, torch.zeros_like(values))
    maximum = float(finite_values.abs().max().item())
    if maximum == 0.0:
        scale = 1.0
    else:
        scale = float((torch.tensor(maximum, dtype=torch.float32) / 7.0).item())

    scale_tensor = torch.tensor(scale, dtype=torch.float32)
    codes = torch.round(finite_values / scale_tensor).clamp(-8, 7).to(torch.int8)
    return QuantizedTensor(pack_int4(codes), scale, shape)


def dequantize_int4(quantized: QuantizedTensor) -> torch.Tensor:
    """Dequantize packed INT4 values to an approximate CPU FP16 tensor."""
    if not isinstance(quantized, QuantizedTensor):
        raise TypeError("quantized must be a QuantizedTensor")
    if not math.isfinite(quantized.scale) or quantized.scale <= 0:
        raise ValueError("scale must be a finite positive number")
    if any(
        isinstance(dimension, bool)
        or not isinstance(dimension, int)
        or dimension < 0
        for dimension in quantized.shape
    ):
        raise ValueError("shape dimensions must be non-negative integers")

    count = math.prod(quantized.shape)
    codes = unpack_int4(quantized.packed_values, count).to(torch.float32)
    values = (codes * torch.tensor(quantized.scale, dtype=torch.float32)).to(
        torch.float16
    )
    return values.reshape(quantized.shape)