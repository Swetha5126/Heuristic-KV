# TypeKV Architecture

## Problem statement

Multi-turn agent workflows retain large FP16 KV caches. Eviction loses token
history and ordinary approximation may corrupt identifiers or tool arguments.
TypeKV preserves every token position and provides a reversible exact restoration
path.

## Architecture

```mermaid
flowchart LR
    A[Agent conversation] --> B[Semantic tagger]
    B --> C[Precision router]
    C -->|Protected blocks| D[FP16 hot tier]
    C -->|Eligible blocks| E[INT4 quantizer]
    E --> F[XOR residual encoder]
    F --> G[Compressed CPU residuals]
    G --> H[Exact decoder]
    E --> I[Fast approximate execution]
```

## Data flow

An FP16 tensor is quantized to signed INT4 and dequantized deterministically.
The original and dequantized FP16 `uint16` bit patterns are XORed. The residual
is compressed and stored with packed INT4 values, scale, shape, dtype, metadata,
and SHA-256 integrity checksums.

## Components

- **Semantic tagging:** deterministic rules tag identifiers, schemas, arguments,
  constraints, tool output, and recent context.
- **Precision routing:** blocks containing protected tags remain FP16; other
  blocks may use INT4.
- **Tiered storage:** in-memory simulation distinguishes hot FP16 blocks from
  compressed INT4 plus residual storage.
- **Fast mode:** exposes the deterministic dequantized approximation.
- **Exact mode:** decompresses residuals and restores original FP16 bits.

## Memory model

Packed INT4 uses at least one byte per two values. Exact residual storage is
payload-dependent and can exceed the FP16 tensor. Exact restoration temporarily
requires reconstructed FP16 memory. The implementation is CPU-only and is not
a GPU memory measurement.

## Limitations

Fast mode is approximate and must not be used for consequential tool arguments
without exact validation. No trained semantic model or real GPU KV integration
is included. Benchmark values are measured CPU execution values, not hardware
GPU throughput or accuracy guarantees.

## Testing

Pytest verifies packing, special FP16 values, all 65,536 bit patterns, metadata,
serialization, corruption detection, routing, storage, simulation, and benchmark
consistency.