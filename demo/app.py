"""Interactive CPU-backed demonstration for the TypeKV prototype."""

import numpy as np
import pandas as pd
import streamlit as st
import torch

from typekv.benchmark import benchmark_tensor
from typekv.codec import decode, encode
from typekv.agent_simulator import run_demo
from typekv.execution_modes import exact_mode, fast_mode
from typekv.precision_router import PrecisionRouter
from typekv.semantic_tagger import tag_text


st.set_page_config(page_title="TYPEKV - Intelligent KV Cache Compression",
                   page_icon="T", layout="wide")
st.markdown("<h1 style='color:#1f4e79'>TYPEKV – Intelligent KV Cache Compression</h1>",
            unsafe_allow_html=True)
st.caption("CPU reference prototype | No GPU memory or TPOT claims")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Compression", "Routing", "Agent Simulation"])

with tab1:
    st.subheader("Project overview")
    st.write(
        "TypeKV combines deterministic semantic tagging, block-level precision "
        "routing, signed INT4, and a compressed XOR residual for exact FP16 "
        "restoration."
    )
    st.warning("Residual encoding is reversible; it does not make Fast Mode lossless.")

with tab2:
    st.subheader("Tensor codec")
    size = st.slider("Number of FP16 values", 16, 4096, 512)
    seed = st.number_input("Seed", 0, 10000, 42)
    if st.button("Generate and benchmark"):
        generator = torch.Generator().manual_seed(int(seed))
        tensor = torch.randn(size, generator=generator, dtype=torch.float32).to(torch.float16)
        encoded = encode(tensor)
        restored = decode(encoded)
        exact = torch.equal(tensor.view(torch.uint16), restored.view(torch.uint16))
        fast = fast_mode(tensor)
        exact_result = exact_mode(tensor)
        result = benchmark_tensor(tensor)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Original bytes", result.original_fp16_bytes)
        c2.metric("Encoded bytes", result.total_encoded_bytes)
        c3.metric("Compression ratio", f"{result.compression_ratio:.2f}x")
        c4.metric("Exact restoration", "Yes" if exact else "No")
        st.write({
            "Packed INT4 bytes": encoded.packed_int4_size_bytes,
            "Compressed residual bytes": encoded.compressed_residual_size_bytes,
            "Fast latency ms": round(fast.latency_ms, 4),
            "Exact latency ms": round(exact_result.latency_ms, 4),
        })

with tab3:
    st.subheader("Semantic tagging and precision routing")
    text = st.text_area(
        "Conversation text",
        "Customer ID: C1024; Transaction ID: T9087; validate before tool call",
    )
    tags = tag_text(text, recent_turn=True)
    st.dataframe(pd.DataFrame([
        {"category": x.category, "text": x.text, "importance": x.importance,
         "protect": x.protect}
        for x in tags
    ]))
    block_size = st.slider("Block size", 8, 128, 32)
    decisions = PrecisionRouter(block_size).route(len(text), tags)
    st.bar_chart(pd.DataFrame([
        {"Block": d.block_index, "FP16": d.precision == "fp16"}
        for d in decisions
    ]).set_index("Block"))

with tab4:
    st.subheader("Five-turn agent scenario")
    if st.button("Run deterministic scenario"):
        results = run_demo()
        st.dataframe(pd.DataFrame([
            {
                "Mode": name,
                "Customer": result.retrieved.get("customer_id"),
                "Transaction": result.retrieved.get("transaction_id"),
                "Tool arguments valid": result.tool_arguments_valid,
                "Exact recovery": result.exact_recovery,
            }
            for name, result in results.items()
        ]))