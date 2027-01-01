"""Deterministic multi-turn agent workflow simulator."""

from __future__ import annotations

from dataclasses import dataclass
import re
import torch

from .codec import encode, decode
from .quantizer import quantize_fp16, dequantize_int4


@dataclass(frozen=True)
class AgentResult:
    mode: str
    retrieved: dict[str, str]
    tool_arguments_valid: bool
    exact_recovery: bool


CUSTOMER_ID = "C1024"
TRANSACTION_ID = "T9087"
PRODUCT_ID = "P2056"


def _workload() -> list[str]:
    return [
        f"Customer ID: {CUSTOMER_ID}; Transaction ID: {TRANSACTION_ID}; Product ID: {PRODUCT_ID}",
        "Long tool output: inventory system returned 512 records with no schema changes.",
        "User requests a product summary.",
        "Long tool output: catalog service returned P2056 with price and availability.",
        "Retrieve the original transaction ID and customer ID.",
    ]


def retrieve_ids(text: str) -> dict[str, str]:
    customer = re.search(r"\bC\d{4}\b", text)
    transaction = re.search(r"\bT\d{4}\b", text)
    product = re.search(r"\bP\d{4}\b", text)
    return {
        key: match.group()
        for key, match in (
            ("customer_id", customer), ("transaction_id", transaction),
            ("product_id", product),
        )
        if match is not None
    }


def validate_tool_arguments(arguments: dict[str, str]) -> bool:
    return bool(arguments.get("transaction_id") == TRANSACTION_ID
                and arguments.get("customer_id") == CUSTOMER_ID)


def run_simulation(mode: str = "exact") -> AgentResult:
    conversation = "\n".join(_workload())
    tensor = torch.tensor([1.0, -1.0, 0.5, -0.25], dtype=torch.float16)
    if mode.lower() == "uniform_int4":
        q = quantize_fp16(tensor)
        output = dequantize_int4(q)
        exact = False
    elif mode.lower() == "typekv_fast":
        encoded = encode(tensor)
        q = quantize_fp16(tensor)
        output = dequantize_int4(q)
        exact = False
    elif mode.lower() in {"exact", "typekv_exact"}:
        encoded = encode(tensor)
        output = decode(encoded)
        exact = torch.equal(output.view(torch.uint16), tensor.view(torch.uint16))
    else:
        output = tensor
        exact = True

    retrieved = retrieve_ids(conversation)
    return AgentResult(mode, retrieved,
                       validate_tool_arguments(retrieved),
                       exact)


def run_demo() -> dict[str, AgentResult]:
    return {
        "Full FP16": run_simulation("full_fp16"),
        "Uniform INT4": run_simulation("uniform_int4"),
        "TypeKV Fast": run_simulation("typekv_fast"),
        "TypeKV Exact": run_simulation("typekv_exact"),
    }