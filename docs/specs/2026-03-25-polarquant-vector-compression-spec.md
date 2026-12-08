# Spec: PolarQuant Vector Compression

- Status: Accepted (Design — SQ int8 fallback currently implemented in `docindex`)
- Date: 2026-03-25
- ADR: `docs/adr/2026-03-25-polarquant-vector-compression.md`

## Overview

Design specification for implementing PolarQuant (arXiv:2502.02617) polar-coordinate quantization in Rust to achieve ~8x compression of `docindex` embedding vectors.
Three phases: Phase 0 (pre-benchmark validation) → Phase A (standalone crate + recall verification) → Phase B (`docindex` integration).

## Phase 0: Pre-Benchmark Gate (Python)

Before building the Phase A crate, validate core assumptions on 1,000 `nomic-embed` vectors after applying the Randomized Hadamard Transform (RHT):
1. **KS-test**: Verify per-coordinate Gaussianity (`p-value > 0.05`).
2. **Inner product distortion**: Measure correlation between `cos(RHT(x), RHT(y))` and `cos(x, y)` across 100 pairs.
3. **Angle distribution**: Visually verify that Level-1 polar angles match the theoretical distribution `f_Ψ`.

- **Pass criteria**: ≥90% KS-test pass rate, inner product correlation ≥ 0.99, matching angle histogram.
- **If failed**: Abort Phase A and fall back to int8 scalar quantization (SQ) or explore alternative preconditioners.

## Phase A: Standalone Crate `polar-quant`

### A1. Randomized Hadamard Transform

- Random `±1` diagonal matrix `D` followed by Walsh-Hadamard Transform `H`.
- Zero-pad `d = 768` to `1024`, apply WHT, and **retain all 1024 coordinates (no truncation)** so the transform remains isometric (`T^T · T = I`).
- In-place butterfly `O(d log d)`.
- Deterministic shared seed reproduces `D` across encode and decode.

### A2. Recursive Polar Transform (`L = 4`)

```
Input: x ∈ R^1024 (after zero-pad + RHT, no truncation)

L1: (x[2i-1], x[2i]) → r[i] = hypot(a, b), ψ[i] = atan2(b, a).rem_euclid(2π) ∈ [0, 2π)
    Note: std::f32::atan2 returns (-π, π], so normalize to [0, 2π) with rem_euclid(2π)
    512 radii + 512 angles

L2: (r[2j-1], r[2j]) → r'[j] = hypot(a, b), ψ'[j] = atan(b / a) ∈ [0, π/2]
    256 radii + 256 angles

L3: → 128 radii + 128 angles
L4: → 64 radii + 64 angles

Total: 64 final radii + 960 angles
```

### A3. Non-Uniform Angle Quantization

Equal-probability-mass bins under `f_Ψ(ψ) = Γ(2^(l-1)) / (2^(2^(l-1)-2) · Γ(2^(l-2))²) · sin^(2^(l-1)-1)(2ψ)`:

| Level | Range | Bits | Bins | Storage |
|-------|-------|------|------|---------|
| L1 | `[0, 2π)` | 4 | 16 | `512 × 4 bit = 256 B` |
| L2 | `[0, π/2]` | 2 | 4 | `256 × 2 bit = 64 B` |
| L3 | `[0, π/2]` | 2 | 4 | `128 × 2 bit = 32 B` |
| L4 | `[0, π/2]` | 2 | 4 | `64 × 2 bit = 16 B` |

Bin boundaries are computed offline via numerical integration and stored as `const` tables.

### A4. Encode/Decode API

```rust
pub struct PolarQuantConfig {
    original_dim: usize,             // 768
    working_dim: usize,              // 1024 (polar transform working dimension, no truncation)
    levels: usize,                   // 4
    seed: u64,                       // Hadamard random seed
    radii_precision: RadiiPrecision, // F16 | F32
}

pub struct CompressedVector {
    radii: Vec<half::f16>,  // 64 values (or f32) — 1024 / 2^4
    angles: Vec<u8>,        // Bit-packed angles (~368 B)
}

pub enum RadiiPrecision {
    F16,  // 64 × 2 B = 128 B
    F32,  // 64 × 4 B = 256 B
}

/// Compress an f32 vector into a CompressedVector.
pub fn encode(config: &PolarQuantConfig, vector: &[f32]) -> CompressedVector;

/// Reconstruct an f32 vector from a CompressedVector.
/// Inverse order: dequantize angles → inverse polar (recursive sin/cos) → inverse RHT → truncate to 768.
pub fn decode(config: &PolarQuantConfig, compressed: &CompressedVector) -> Vec<f32>;

/// Serialized compressed vector size in bytes.
pub fn compressed_size(config: &PolarQuantConfig) -> usize;
```

### A5. Recall Benchmark

- Sample 1,000 vectors from an existing `docindex` index.
- Measure `recall@10` across 100 queries versus FP32 brute-force.
- Compare `f16` vs `f32` radii.
- **Pass criteria**: `recall@10 >= 95%`.
- **If failed**: Halt Phase B integration and use int8 scalar quantization (SQ) instead.

## Phase B: `docindex` Integration (If Phase A Passes)

### B1. `vectors.bin` Format v2 (Proposed PolarQuant Layout)

```
[Header: 16 bytes]
  magic: u32 = 0x504F4C51  ("POLQ")
  version: u32 = 2
  dim: u32 = 768
  flags: u32  (bit 0: compressed, bit 1: radii_f16)

[Vectors: N × compressed_size bytes]
  Each vector: [radii | packed_angles]
```

Auto-detect legacy v1 (headerless raw `f32`) when the first 4 bytes do not match the magic header.
*(Note: The currently implemented `vectors.bin` v2 format in `src/store.rs` uses the SQ int8 fallback with magic `"DQVX"`.)*

### B2. Search Path Changes

```
Before: load_all_vectors() → Vec<f32> → cosine_similarity()
After:  load_compressed_vectors() → Vec<CompressedVector>
        → decode candidates → SIMD cosine similarity
```

Optional two-pass optimization for large indexes:
1. L1 filter using compressed radii norms.
2. Decode top candidates and compute exact cosine similarity.

### B3. Migration

Re-pack existing v1 indexes into v2 format while retaining backward-compatible v1 reading.

## Planned Dependencies (Phase A/B)

```toml
[dependencies]
simsimd = "6.5"     # SIMD cosine/dot
half = "2"          # f16 radii
```

## Executable DoD (Phase A)

- [ ] #1 Hadamard WHT round-trip restores 768-dim vector within `< 1e-5` error (`test_hadamard_roundtrip`)
- [ ] #2 Polar transform `L = 4` on 1024-dim produces L1=512, L2=256, L3=128, L4=64 angles and 64 radii (`test_polar_transform_dimensions`)
- [ ] #3 Encode → Decode round-trip cosine similarity `>= 0.95` at 4-bit (`test_encode_decode_roundtrip`)
- [ ] #4 Compressed size `<= 500` bytes (`f16` radii: `64 × 2 = 128 B` + packed angles `368 B` = `496 B`) (`test_compressed_size`)
- [ ] #5 Real `nomic-embed` vectors achieve `recall@10 >= 95%` (`recall_benchmark --ignored`)
- [ ] #6 `f16` vs `f32` radii recall comparison report (`radii_comparison --ignored`)

### Review Checklist

- [ ] Consistent random seed across encode and decode
- [ ] Full 1024-dim preserved during polar transform and truncated back to 768-dim after inverse RHT
- [ ] Mathematically verified non-uniform quantizer bin boundaries
- [ ] Legacy v1 `vectors.bin` backward compatibility maintained
