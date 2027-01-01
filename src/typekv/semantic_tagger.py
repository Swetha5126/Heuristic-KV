"""Deterministic rule-based semantic tagging for TypeKV demonstrations."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


@dataclass(frozen=True)
class SemanticTag:
    category: str
    start: int
    end: int
    text: str
    importance: float
    protect: bool


_PATTERNS = {
    "SCHEMA": (r"\b(?:JSON\s+)?(?:schema|api|endpoint|field|type)\b", 0.75),
    "IDENTIFIER": (r"\b(?:C|T|P)\d{4}\b|(?<![\w])(?:customer|transaction|product)\s*id\b", 0.95),
    "ARGUMENT": (r"\b(?:argument|parameter|function|tool[_ -]?call|tool)\b", 0.82),
    "CONSTRAINT": (r"\b(?:must|never|always|required|before|after|validate|limit)\b", 0.88),
    "TOOL_OUTPUT": (r"\b(?:tool output|result|response|returned|status)\b", 0.70),
}


def tag_text(text: str, recent_turn: bool = False) -> list[SemanticTag]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tags: list[SemanticTag] = []
    for category, (pattern, score) in _PATTERNS.items():
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            end = match.end()
            if category == "IDENTIFIER" and re.search(
                r"\b(?:customer|transaction|product)\s*id\b", match.group(), re.I
            ):
                tail = re.match(r"\s*[:=]?\s*[A-Za-z]?\d{4}", text[end:])
                if tail:
                    end += tail.end()
            tags.append(SemanticTag(category, match.start(), end,
                                    text[match.start():end], score, True))
    if recent_turn:
        tags.append(SemanticTag("RECENT_CONTEXT", 0, len(text), text, 0.99, True))
    if not tags:
        tags.append(SemanticTag("GENERAL_CONTEXT", 0, len(text), text, 0.35, False))
    return sorted(tags, key=lambda tag: (tag.start, tag.category))


def tag_conversation(turns: Iterable[str], recent_context_turns: int = 1) -> list[SemanticTag]:
    turn_list = list(turns)
    first_recent = max(0, len(turn_list) - max(0, recent_context_turns))
    return [
        tag
        for index, turn in enumerate(turn_list)
        for tag in tag_text(turn, recent_turn=index >= first_recent)
    ]


class SemanticTagger:
    def __init__(self, recent_context_turns: int = 1):
        self.recent_context_turns = recent_context_turns

    def tag(self, text: str, recent_turn: bool = False) -> list[SemanticTag]:
        return tag_text(text, recent_turn=recent_turn)

    def tag_conversation(self, turns: Iterable[str]) -> list[SemanticTag]:
        return tag_conversation(turns, self.recent_context_turns)