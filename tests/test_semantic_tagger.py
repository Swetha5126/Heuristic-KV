import pytest

from typekv.semantic_tagger import SemanticTagger, tag_text


def test_tags_identifiers_and_recent_context() -> None:
    tags = tag_text("Customer ID: C1024; Transaction ID: T9087", recent_turn=True)
    categories = {tag.category for tag in tags}
    assert "IDENTIFIER" in categories
    assert "RECENT_CONTEXT" in categories
    assert all(tag.protect for tag in tags if tag.category in {"IDENTIFIER", "RECENT_CONTEXT"})


def test_tag_conversation_is_deterministic() -> None:
    tagger = SemanticTagger(recent_context_turns=1)
    turns = ["Customer ID C1024", "API tool output returned status"]
    assert tagger.tag_conversation(turns) == tagger.tag_conversation(turns)
