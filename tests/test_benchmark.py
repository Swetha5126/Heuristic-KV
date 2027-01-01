import torch

from typekv.benchmark import benchmark_tensor


def test_benchmark_is_consistent() -> None:
    values = torch.randn(128, dtype=torch.float32).to(torch.float16)
    result = benchmark_tensor(values, repeated_runs=2)
    assert result.original_fp16_bytes == 256
    assert result.packed_int4_bytes == 64
    assert result.total_encoded_bytes >= result.packed_int4_bytes
    assert result.restoration_correct
