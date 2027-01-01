"""In-memory simulation of hot, compressed, and cold KV storage tiers."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from .codec import EncodedTensor, decode, encode
from .quantizer import dequantize_int4, quantize_fp16


@dataclass
class StoredBlock:
    block_id: str
    start_token: int
    end_token: int
    hot_tensor: torch.Tensor | None = None
    encoded: EncodedTensor | None = None
    pinned: bool = False


class TieredStore:
    def __init__(self) -> None:
        self.blocks: dict[str, StoredBlock] = {}
        self.resident_bytes = 0
        self.total_bytes = 0

    def store(self, block_id: str, tensor: torch.Tensor, start_token: int = 0,
              compressed: bool = True, pinned: bool = False) -> StoredBlock:
        if tensor.dtype is not torch.float16:
            raise TypeError("KV blocks must be torch.float16 tensors")
        if isinstance(start_token, bool) or not isinstance(start_token, int) or start_token < 0:
            raise ValueError("start_token must be a non-negative integer")
        numel = tensor.numel()
        if compressed:
            encoded = encode(tensor)
            block = StoredBlock(block_id, start_token, start_token + numel,
                                encoded=encoded, pinned=pinned)
            resident = len(encoded.packed_int4)
            total = resident + len(encoded.residual)
        else:
            block = StoredBlock(block_id, start_token, start_token + numel,
                                hot_tensor=tensor.detach().clone(), pinned=pinned)
            resident = tensor.numel() * tensor.element_size()
            total = resident
        self.blocks[block_id] = block
        self._recalculate()
        return block

    def retrieve(self, block_id: str) -> torch.Tensor:
        block = self.blocks.get(block_id)
        if block is None:
            raise KeyError(block_id)
        if block.hot_tensor is not None:
            return block.hot_tensor
        if block.encoded is None:
            raise RuntimeError("block has no stored payload")
        return decode(block.encoded)

    def prefetch(self, block_id: str) -> torch.Tensor:
        block = self.blocks.get(block_id)
        if block is None:
            raise KeyError(block_id)
        if block.hot_tensor is None and block.encoded is not None:
            block.hot_tensor = decode(block.encoded)
        self._recalculate()
        return block.hot_tensor

    def pin(self, block_id: str) -> None:
        block = self.blocks.get(block_id)
        if block is None:
            raise KeyError(block_id)
        block.pinned = True

    def spill(self, block_id: str) -> None:
        block = self.blocks.get(block_id)
        if block is None:
            raise KeyError(block_id)
        if not block.pinned:
            block.hot_tensor = None
        self._recalculate()

    def fast_view(self, block_id: str) -> torch.Tensor:
        block = self.blocks.get(block_id)
        if block is None:
            raise KeyError(block_id)
        if block.hot_tensor is not None:
            return block.hot_tensor
        if block.encoded is None:
            raise RuntimeError("block has no payload")
        from .quantizer import QuantizedTensor
        q = QuantizedTensor(block.encoded.packed_int4, block.encoded.scale,
                            block.encoded.shape)
        return dequantize_int4(q)

    def _recalculate(self) -> None:
        resident = 0
        total = 0
        for block in self.blocks.values():
            if block.hot_tensor is not None:
                resident += block.hot_tensor.numel() * block.hot_tensor.element_size()
            if block.encoded is not None:
                resident += len(block.encoded.packed_int4)
                total += len(block.encoded.packed_int4) + len(block.encoded.residual)
                if block.hot_tensor is not None:
                    resident += block.hot_tensor.numel() * 2
            elif block.hot_tensor is not None:
                resident = resident
                total += block.hot_tensor.numel() * block.hot_tensor.element_size()
        self.resident_bytes = resident
        self.total_bytes = total or resident