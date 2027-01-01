from typekv.precision_router import PrecisionRouter
from typekv.semantic_tagger import tag_text


def test_router_protects_block_with_identifier() -> None:
    text = "prefix Customer ID: C1024 suffix"
    tags = tag_text(text)
    decisions = PrecisionRouter(block_size=8).route(len(text), tags)
    assert any(d.precision == "fp16" for d in decisions)


def test_router_returns_int4_for_empty_eligible_context() -> None:
    decisions = PrecisionRouter(block_size=16).route(32, [])
    assert all(d.precision == "int4" for d in decisions)