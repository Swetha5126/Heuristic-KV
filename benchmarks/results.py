"""Print an actual CPU benchmark for the TypeKV prototype."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from typekv.benchmark import benchmark_tensor


def main() -> None:
    tensor = torch.Generator().manual_seed(42)
    values = torch.randn(4096, generator=tensor, dtype=torch.float32).to(torch.float16)
    result = benchmark_tensor(values, repeated_runs=5)
    print(result)


if __name__ == "__main__":
    main()