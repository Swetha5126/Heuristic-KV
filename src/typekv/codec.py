"""Bit-exact reversible FP16 codec using an INT4 base and XOR residual."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import hashlib
import struct
from typing import Any, Mapping
import zlib

import numpy as np
import torch

from .quantizer import QuantizedTensor, dequantize_int4, quantize_fp16

try:
    import zstandard
except ImportError:  # pragma: no cover - exercised only without the optional wheel
    zstandard = None


_MAGIC = b"TKV1"
_FORMAT_VERSION = 1


@dataclass(frozen=True)
class EncodedTensor:
    """Serializable FP16 tensor representation with a reversible residual."""

    packed_int4: bytes
    scale: float
    shape: tuple[int, ...]
    dtype: str
    residual: bytes
    residual_codec: str
    residual_uncompressed_size: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.dtype != "float16":
            raise ValueError("only float16 tensors are supported")
        if any(
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 0
            for dimension in self.shape
        ):
            raise ValueError("shape dimensions must be non-negative integers")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scale must be a finite positive number")
        if self.residual_codec not in {"zstd", "zlib"}:
            raise ValueError(f"unsupported residual codec: {self.residual_codec}")
        if (
            isinstance(self.residual_uncompressed_size, bool)
            or not isinstance(self.residual_uncompressed_size, int)
            or self.residual_uncompressed_size != math.prod(self.shape) * 2
        ):
            raise ValueError("residual size does not match the FP16 tensor shape")
        if len(self.packed_int4) != (math.prod(self.shape) + 1) // 2:
            raise ValueError("packed INT4 size does not match the tensor shape")
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def compressed_residual_size_bytes(self) -> int:
        """Actual compressed residual byte count (not a savings estimate)."""
        return len(self.residual)

    @property
    def packed_int4_size_bytes(self) -> int:
        """Actual packed INT4 byte count."""
        return len(self.packed_int4)

    @property
    def serialized_size_bytes(self) -> int:
        """Actual total serialized size, including metadata and payloads."""
        return len(self.to_bytes())

    def to_bytes(self) -> bytes:
        """Serialize the tensor with a versioned JSON header and binary payload."""
        header = {
            "version": _FORMAT_VERSION,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "scale": self.scale,
            "residual_codec": self.residual_codec,
            "residual_uncompressed_size": self.residual_uncompressed_size,
            "packed_size": len(self.packed_int4),
            "residual_size": len(self.residual),
            "metadata": dict(self.metadata),
        }
        try:
            encoded_header = json.dumps(
                header, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata/header is not JSON-serializable") from exc
        return (
            struct.pack(">4sI", _MAGIC, len(encoded_header))
            + encoded_header
            + self.packed_int4
            + self.residual
        )

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> EncodedTensor:
        """Deserialize and validate a versioned tensor payload."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("encoded tensor data must be bytes-like")
        blob = bytes(data)
        prefix_size = struct.calcsize(">4sI")
        if len(blob) < prefix_size:
            raise ValueError("encoded tensor is shorter than its file header")
        magic, header_size = struct.unpack(">4sI", blob[:prefix_size])
        if magic != _MAGIC:
            raise ValueError("invalid encoded tensor magic")
        header_end = prefix_size + header_size
        if header_end > len(blob):
            raise ValueError("encoded tensor has a truncated metadata header")
        try:
            header = json.loads(blob[prefix_size:header_end].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("encoded tensor metadata is invalid") from exc
        if not isinstance(header, dict) or header.get("version") != _FORMAT_VERSION:
            raise ValueError("unsupported encoded tensor format version")

        packed_size = header.get("packed_size")
        residual_size = header.get("residual_size")
        if (
            isinstance(packed_size, bool)
            or not isinstance(packed_size, int)
            or packed_size < 0
            or isinstance(residual_size, bool)
            or not isinstance(residual_size, int)
            or residual_size < 0
        ):
            raise ValueError("encoded tensor payload sizes are invalid")
        payload_end = header_end + packed_size + residual_size
        if payload_end != len(blob):
            raise ValueError("encoded tensor payload is truncated or has trailing data")

        shape_data = header.get("shape")
        metadata = header.get("metadata", {})
        if (
            not isinstance(shape_data, list)
            or not isinstance(metadata, dict)
            or not isinstance(header.get("scale"), (int, float))
            or isinstance(header.get("scale"), bool)
            or not isinstance(header.get("dtype"), str)
            or not isinstance(header.get("residual_codec"), str)
            or not isinstance(header.get("residual_uncompressed_size"), int)
        ):
            raise ValueError("encoded tensor metadata fields are invalid")

        return cls(
            packed_int4=blob[header_end : header_end + packed_size],
            scale=float(header["scale"]),
            shape=tuple(shape_data),
            dtype=header["dtype"],
            residual=blob[header_end + packed_size : payload_end],
            residual_codec=header["residual_codec"],
            residual_uncompressed_size=header["residual_uncompressed_size"],
            metadata=metadata,
        )


def _compress_residual(data: bytes) -> tuple[str, bytes]:
    if zstandard is not None:
        return "zstd", zstandard.ZstdCompressor(level=3).compress(data)
    return "zlib", zlib.compress(data)


def _decompress_residual(encoded: EncodedTensor) -> bytes:
    expected_size = encoded.residual_uncompressed_size
    if encoded.residual_codec == "zstd":
        if zstandard is None:
            raise RuntimeError("zstandard is required to decode this tensor")
        try:
            data = zstandard.ZstdDecompressor().decompress(
                encoded.residual, max_output_size=expected_size + 1
            )
        except zstandard.ZstdError as exc:
            raise ValueError("compressed Zstandard residual is invalid") from exc
    else:
        decompressor = zlib.decompressobj()
        try:
            data = decompressor.decompress(encoded.residual, expected_size + 1)
            if len(data) > expected_size or decompressor.unconsumed_tail:
                raise ValueError("compressed residual exceeds its declared size")
            data += decompressor.flush()
        except zlib.error as exc:
            raise ValueError("compressed zlib residual is invalid") from exc
        if not decompressor.eof:
            raise ValueError("compressed zlib residual is incomplete")
        if decompressor.unused_data:
            raise ValueError("compressed residual contains trailing data")

    if len(data) != expected_size:
        raise ValueError(
            f"residual expands to {len(data)} bytes; expected {expected_size}"
        )
    return data


def encode(tensor: torch.Tensor) -> EncodedTensor:
    """Encode an FP16 tensor into packed INT4 plus a compressed XOR residual.

    The quantized/dequantized base is approximate. The residual makes the
    reconstructed tensor's FP16 bit patterns exact. Output and decode are CPU
    side; no GPU memory savings are implied.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("tensor must be a torch.Tensor")
    if tensor.dtype is not torch.float16:
        raise TypeError("encode expects a torch.float16 tensor")

    original = tensor.detach().to(device="cpu").contiguous()
    quantized = quantize_fp16(original)
    base = dequantize_int4(quantized).contiguous()
    original_bits = (
        original.view(torch.uint16).numpy().astype("<u2", copy=False).reshape(-1)
    )
    base_bits = (
        base.view(torch.uint16).numpy().astype("<u2", copy=False).reshape(-1)
    )
    residual_array = np.bitwise_xor(original_bits, base_bits)
    residual_bytes = residual_array.tobytes(order="C")
    codec, compressed_residual = _compress_residual(residual_bytes)
    residual_checksum = hashlib.sha256(compressed_residual).hexdigest()
    residual_xor_checksum = hashlib.sha256(residual_bytes).hexdigest()
    return EncodedTensor(
        packed_int4=quantized.packed_values,
        scale=quantized.scale,
        shape=quantized.shape,
        dtype="float16",
        residual=compressed_residual,
        residual_codec=codec,
        residual_uncompressed_size=len(residual_bytes),
        metadata={
            "quantization": "symmetric-linear-int4-v1",
            "residual": "xor-fp16-u16-v1",
            "residual_sha256": residual_checksum,
            "residual_uncompressed_sha256": residual_xor_checksum,
        },
    )


def decode(encoded: EncodedTensor) -> torch.Tensor:
    """Restore the original FP16 tensor bit-for-bit on CPU."""
    if not isinstance(encoded, EncodedTensor):
        raise TypeError("encoded must be an EncodedTensor")

    residual_sha256 = encoded.metadata.get("residual_sha256")
    if residual_sha256 is not None:
        actual = hashlib.sha256(encoded.residual).hexdigest()
        if not isinstance(residual_sha256, str) or actual != residual_sha256:
            raise ValueError("compressed residual checksum mismatch")

    quantized = QuantizedTensor(
        packed_values=encoded.packed_int4,
        scale=encoded.scale,
        shape=encoded.shape,
    )
    base = dequantize_int4(quantized).contiguous()
    base_bits = (
        base.view(torch.uint16).numpy().astype("<u2", copy=False).reshape(-1)
    )
    residual = _decompress_residual(encoded)
    uncompressed_sha256 = encoded.metadata.get("residual_uncompressed_sha256")
    if uncompressed_sha256 is not None:
        actual = hashlib.sha256(residual).hexdigest()
        if not isinstance(uncompressed_sha256, str) or actual != uncompressed_sha256:
            raise ValueError("decompressed residual checksum mismatch")
    residual_bits = np.frombuffer(residual, dtype="<u2")
    restored_bits = np.bitwise_xor(base_bits, residual_bits).astype(
        np.uint16, copy=True
    )
    return torch.from_numpy(restored_bits).view(torch.float16).reshape(encoded.shape)