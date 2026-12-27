import pytest
import torch

from typekv.quantizer import (
    QuantizedTensor,
    dequantize_int4,
    pack_int4,
    quantize_fp16,
    unpack_int4,
)


def test_pack_unpack_all_signed_int4_values() -> None:
    values = torch.arange(-8, 8, dtype=torch.int8)

    assert unpack_int4(pack_int4(values), values.numel()).tolist() == values.tolist()


def test_pack_odd_number_of_values_uses_zero_padding_nibble() -> None:
    packed = pack_int4([-8, -1, 0, 7, 3])

    assert packed[-1] == 0x03
    assert unpack_int4(packed, 5).tolist() == [-8, -1, 0, 7, 3]


def test_pack_unpack_empty_values() -> None:
    assert pack_int4([]) == b""
    assert unpack_int4(b"", 0).numel() == 0


@pytest.mark.parametrize("values", [[-9], [8], [1.0]])
def test_pack_rejects_invalid_values(values: list[float | int]) -> None:
    with pytest.raises((TypeError, ValueError)):
        pack_int4(values)


def test_unpack_rejects_inconsistent_count_or_payload() -> None:
    with pytest.raises(ValueError, match="expected"):
        unpack_int4(b"\x00", 3)
    with pytest.raises(ValueError, match="non-negative"):
        unpack_int4(b"", -1)


def test_quantize_dequantize_preserves_shape_and_is_approximate() -> None:
    values = torch.tensor(
        [[-4.0, -2.0, -0.5], [0.25, 1.0, 3.5]], dtype=torch.float16
    )

    quantized = quantize_fp16(values)
    reconstructed = dequantize_int4(quantized)

    assert quantized.shape == tuple(values.shape)
    assert reconstructed.shape == values.shape
    assert reconstructed.dtype is torch.float16
    assert torch.max(torch.abs(reconstructed.float() - values.float())).item() <= (
        quantized.scale / 2 + 0.002
    )


def test_quantization_handles_non_finite_and_signed_zero() -> None:
    bits = torch.tensor([0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E01], dtype=torch.uint16)
    values = bits.view(torch.float16)

    quantized = quantize_fp16(values)
    reconstructed = dequantize_int4(quantized)

    assert reconstructed.shape == values.shape
    assert quantized.scale > 0
    assert unpack_int4(quantized.packed_values, values.numel()).tolist() == [
        0,
        0,
        0,
        0,
        0,
    ]


def test_empty_quantization_preserves_shape() -> None:
    values = torch.empty((2, 0, 3), dtype=torch.float16)

    quantized = quantize_fp16(values)

    assert quantized == QuantizedTensor(b"", 1.0, (2, 0, 3))
    assert tuple(dequantize_int4(quantized).shape) == (2, 0, 3)


def test_odd_sized_multidimensional_quantization() -> None:
    values = torch.arange(15, dtype=torch.float16).reshape(3, 5)

    quantized = quantize_fp16(values)
    reconstructed = dequantize_int4(quantized)

    assert len(quantized.packed_values) == 8
    assert tuple(reconstructed.shape) == (3, 5)