# TypeKV

**Team:** Heuristic  
**Samsung SIC GenAI Hackathon | Problem 1**

TypeKV is a prototype for reversible KV-cache compression in multi-turn
agentic workflows.

The implementation combines deterministic semantic tagging, precision-aware
block routing, signed INT4 quantization, and compressed XOR residual encoding.
Every FP16 token position is retained, and exact mode reconstructs the original
`uint16` FP16 bit patterns.

The CPU-side codec quantizes an FP16 tensor to signed INT4, packs two values per
byte, dequantizes that representation, then stores a compressed XOR residual
between the original and dequantized FP16 bit patterns. Decoding XORs the same
residual with the same dequantized base, restoring the original bit patterns
exactly (including signed zero, infinities, NaN payloads, and subnormals).

```python
import torch

from typekv import EncodedTensor, decode, encode

original = torch.tensor([[1.0, -0.0], [float("inf"), 0.5]], dtype=torch.float16)
encoded = encode(original)
restored = decode(encoded)

# A portable artifact can be written to a file and loaded again.
payload = encoded.to_bytes()
restored = decode(EncodedTensor.from_bytes(payload))
```

INT4 dequantization is approximate; exactness comes from the XOR residual.
Residual compression is data-dependent and may increase the total serialized
size. Inspect `encoded.compressed_residual_size_bytes` and
`encoded.serialized_size_bytes` for actual residual and full artifact sizes.
This CPU-side prototype does not yet demonstrate GPU memory savings.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
pip install streamlit pandas matplotlib
```

## Run tests

```bash
pytest -v
```

## Run dashboard

```bash
streamlit run demo/app.py
```

## Benchmark

```bash
python -m benchmarks.results
```

## Limitations

- CPU reference implementation; no CUDA/GPU memory management.
- Residual compression is data-dependent and may increase storage.
- Fast mode is approximate, not mathematically lossless.
- Semantic tagging is rule-based, not a trained model.
- No benchmark target is presented as guaranteed.