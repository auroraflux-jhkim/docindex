# ADR: PolarQuant-Based Vector Compression

- Status: Accepted (Design — SQ int8 fallback currently implemented in `docindex`)
- Date: 2026-03-25

## Context

`docindex` originally stored 768-dim `f32` embedding vectors as raw floats in `vectors.bin` (3,072 bytes/vector).
In large indexes, `load_all_vectors()` loads the entire file into memory, creating a memory bottleneck, and brute-force `O(N × 768)` cosine search slows down as `N` grows.

Applying polar-coordinate quantization from PolarQuant (arXiv:2502.02617) offers:
- ~8x memory reduction (3,072 B → ~372 B)
- Data-oblivious compression (no calibration step required)
- Practical exploration of custom quantization algorithms in Rust

## Decision

Adopt a two-phase approach to evaluate PolarQuant for `docindex`:

**Phase A**: Implement the core algorithm in a standalone `polar-quant` crate and validate recall on `nomic-embed` vectors.
- Acceptance bar: `recall@10 >= 95%` at 4-bit (versus FP32 brute-force).
- Fallback: If Phase A fails, fall back to per-vector int8 scalar quantization (SQ).

**Phase B**: If Phase A succeeds, integrate into `docindex`.
- Update `vectors.bin` format (add header + compressed records).
- Search path: decode candidate vectors → SIMD cosine similarity.

### Technical Decisions

| Item | Decision | Rationale |
|------|----------|-----------|
| Hadamard (`d = 768`) | Zero-pad to 1024, then standard WHT | `O(d log d)`, ~50 lines of Rust |
| Polar transform | `L = 4` recursive using `std` `atan2`/`hypot` | No `nalgebra` dependency needed |
| Angle quantization | `4 + 2 + 2 + 2` bits (per paper) | Hardcoded non-uniform bin boundaries |
| Radius precision | Compare `f16` vs `f32` experimentally | Choose based on recall |
| Search | Decode → SIMD cosine | Direct compressed-domain distance adds research-level complexity |
| Scope | Leaf nodes only | Keep RAPTOR summary vectors in `f32` |

## Alternatives Considered

1. **SQ (int8)**: ~4x compression, >99% recall, simple and reliable (subsequently implemented in `src/quant.rs` as `vectors.bin` v2).
2. **BQ (binary)**: 32x compression, 92–96% recall — too aggressive on recall.
3. **PQ (Product Quantization)**: 16–64x compression, but requires k-means calibration and struggles with incremental updates.
4. **Status quo**: Leaves the memory bottleneck unresolved.

## Risks

- PolarQuant's theoretical assumption (concentrated angle distributions after random preconditioning) must be validated empirically on `nomic-embed` vectors in Phase A.
- Since 768 is not a power of two, zero-padding to 1024 requires careful handling to preserve isometry.

## Impact

- Phase A: Standalone crate (no changes to `docindex`).
- Phase B: `store.rs` (`vectors.bin` format), `search.rs` (decode + cosine), `api.rs` (compression options).
