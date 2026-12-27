# TypeKV

TypeKV is a prototype for reversible KV-cache compression in multi-turn
agentic workflows.

## Day 1: reversible FP16 codec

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

Run the tests with:

```bash
pytest -v
```