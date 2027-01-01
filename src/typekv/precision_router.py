"""Block-level precision routing based on semantic protection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class RoutingDecision:
    block_index: int
    precision: str
    protected_tokens: tuple[int, ...]
    reason: str


class PrecisionRouter:
    def __init__(self, block_size: int = 64, protect_categories: Sequence[str] | None = None):
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        self.block_size = block_size
        self.protect_categories = set(protect_categories or (
            "SCHEMA", "IDENTIFIER", "ARGUMENT", "CONSTRAINT", "RECENT_CONTEXT"
        ))

    def route(self, token_count: int, tags: Iterable[object] = ()) -> list[RoutingDecision]:
        if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 0:
            raise ValueError("token_count must be a non-negative integer")
        protected = set()
        for tag in tags:
            category = getattr(tag, "category", None)
            if category in self.protect_categories:
                start = getattr(tag, "start", 0)
                end = getattr(tag, "end", start)
                if isinstance(start, int) and isinstance(end, int):
                    protected.update(range(max(0, start), min(token_count, end)))

        decisions = []
        for block_index, start in enumerate(range(0, token_count, self.block_size)):
            tokens = tuple(range(start, min(token_count, start + self.block_size)))
            critical = tuple(token for token in tokens if token in protected)
            if critical:
                precision = "fp16"
                reason = "Protected semantic token(s) are present in this block"
            else:
                precision = "int4"
                reason = "No protected semantic token; eligible for INT4 routing"
            decisions.append(RoutingDecision(block_index, precision, critical, reason))
        return decisions

    def route_blocks(self, token_count: int, tags: Iterable[object] = ()) -> list[RoutingDecision]:
        return self.route(token_count, tags)