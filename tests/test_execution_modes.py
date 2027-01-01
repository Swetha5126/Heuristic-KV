import torch

from typekv.execution_modes import exact_mode, fast_mode


def test_modes_report_execution_properties() -> None:
    values = torch.tensor([1.0, -1.0, 0.5], dtype=torch.float16)
    fast = fast_mode(values)
    exact = exact_mode(values)
    assert fast.approximate and not fast.exact_restored
    assert not exact.approximate and exact.exact_restored
    assert torch.equal(exact.tensor.view(torch.uint16), values.view(torch.uint16))
