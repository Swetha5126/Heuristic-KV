import pytest
import torch

from typekv.codec import EncodedTensor, decode, encode


def assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype is torch.float16
    assert actual.shape == expected.shape
    assert torch.equal(
        actual.contiguous().view(torch.uint16),
        expected.contiguous().view(torch.uint16),
    )


@pytest.mark.parametrize(
    "values",
    [
        torch.tensor([0.0, -0.0, 1.0, -2.5, 65504.0, -65504.0], dtype=torch.float16),
        torch.tensor([[1.0, -1.0, 0.125], [4.0, 2.0, -3.0]], dtype=torch.float16),
        torch.arange(15, dtype=torch.float16).reshape(3, 5),
        torch.empty((2, 0, 3), dtype=torch.float16),
        torch.tensor(1.5, dtype=torch.float16),
    ],
)
def test_codec_restores_normal_extreme_and_shaped_values_bitwise(
    values: torch.Tensor,
) -> None:
    assert_bitwise_equal(decode(encode(values)), values)


def test_codec_preserves_special_fp16_bit_patterns() -> None:
    patterns = torch.tensor(
        [
            0x0000,  # positive zero
            0x8000,  # negative zero
            0x7C00,  # positive infinity
            0xFC00,  # negative infinity
            0x7E01,  # quiet NaN with payload
            0xFE55,  # signed NaN with payload
            0x0001,  # smallest positive subnormal
            0x8001,  # smallest negative subnormal
            0x03FF,  # largest positive subnormal
            0x83FF,  # largest negative subnormal
        ],
        dtype=torch.uint16,
    )
    values = patterns.view(torch.float16)

    restored = decode(encode(values))

    assert_bitwise_equal(restored, values)


def test_codec_roundtrips_every_fp16_bit_pattern() -> None:
    patterns = torch.arange(1 << 16, dtype=torch.int32).to(torch.uint16)
    values = patterns.view(torch.float16)

    assert_bitwise_equal(decode(encode(values)), values)


def test_codec_supports_non_contiguous_input() -> None:
    values = torch.arange(12, dtype=torch.float16).reshape(3, 4).T

    assert not values.is_contiguous()
    assert_bitwise_equal(decode(encode(values)), values)


def test_serialization_roundtrip_preserves_tensor_and_codec_sizes() -> None:
    values = torch.tensor(
        [[0.0, -0.0, 1.0], [float("inf"), float("nan"), 3.0]],
        dtype=torch.float16,
    )
    encoded = encode(values)
    serialized = encoded.to_bytes()
    restored_artifact = EncodedTensor.from_bytes(serialized)

    assert restored_artifact.compressed_residual_size_bytes == len(
        restored_artifact.residual
    )
    assert restored_artifact.packed_int4_size_bytes == len(
        restored_artifact.packed_int4
    )
    assert restored_artifact.serialized_size_bytes == len(serialized)
    assert_bitwise_equal(decode(restored_artifact), values)


@pytest.mark.parametrize("corruption", [b"", b"BAD!\x00\x00\x00\x00"])
def test_deserialization_rejects_invalid_headers(corruption: bytes) -> None:
    with pytest.raises(ValueError):
        EncodedTensor.from_bytes(corruption)


def test_deserialization_rejects_trailing_data() -> None:
    encoded = encode(torch.tensor([1.0], dtype=torch.float16))

    with pytest.raises(ValueError, match="trailing"):
        EncodedTensor.from_bytes(encoded.to_bytes() + b"x")


def test_encoding_rejects_non_fp16_input() -> None:
    with pytest.raises(TypeError, match="float16"):
        encode(torch.tensor([1.0], dtype=torch.float32))


def test_zlib_fallback_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    import typekv.codec as codec_module

    monkeypatch.setattr(codec_module, "zstandard", None)
    values = torch.tensor([1.0, -0.0, float("nan")], dtype=torch.float16)

    encoded = encode(values)

    assert encoded.residual_codec == "zlib"
    assert_bitwise_equal(decode(encoded), values)