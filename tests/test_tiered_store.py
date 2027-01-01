import torch

from typekv.tiered_store import TieredStore


def test_store_retrieve_and_prefetch_preserve_positions() -> None:
    store = TieredStore()
    values = torch.arange(10, dtype=torch.float16).reshape(5, 2)
    store.store("block-1", values, start_token=20, compressed=True)
    block = store.blocks["block-1"]
    assert (block.start_token, block.end_token) == (20, 30)
    restored = store.retrieve("block-1")
    assert torch.equal(restored.view(torch.uint16), values.view(torch.uint16))
    assert store.prefetch("block-1").shape == values.shape
