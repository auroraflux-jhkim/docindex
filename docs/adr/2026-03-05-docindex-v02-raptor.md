# ADR: docindex v0.2 — RAPTOR Recursive Tree

- Date: 2026-03-05
- Status: Accepted
- Related: `docs/specs/2026-03-05-docindex-v02-raptor-spec.md`

## Context

`docindex` v0.1 provides single-level embedding search (collapsed tree).
Applying the core idea of RAPTOR — recursively clustering leaf chunks and summarizing each cluster into higher-level nodes — improves retrieval quality across multiple levels of abstraction.

## Decision

Implement the RAPTOR recursive summary tree in v0.2.

| Decision | Choice | Alternative | Rationale |
|----------|--------|-------------|-----------|
| D1: GMM/PCA implementation | Direct with `nalgebra` | `linfa` | Avoids `ndarray` 0.15 vs 0.16 version conflicts |
| D2: Dimensionality reduction | Direct PCA (768→20) | UMAP | ~50 lines of Rust, zero extra dependencies |
| D3: Cluster count | Fixed heuristic `k = ceil(n/5)` | BIC sweep | Simple starting point; BIC sweep can be added later |
| D4: Summary node storage | Share original `doc_id` | Separate `doc_id` | Distinguishes levels within the same document tree |
| D5: LLM invocation | `mlx_lm.server` over HTTP | Spawn CLI per call | Loads model once, minimizing latency |
| D6: Cluster membership | Hard (`argmax`) | Soft (threshold) | Keeps initial GMM implementation simple |
| D7: Summarization model | `Qwen2.5-0.5B-Instruct-4bit` | 1.5B | ~300 MB footprint with adequate summary quality |

## Consequences

- Add `nalgebra` dependency (for symmetric eigendecomposition).
- Add `reqwest` dependency (for `mlx_lm.server` HTTP requests).
- Add ~300 lines in the `ClusterTree` module for recursive PCA + GMM + summarization.
- Strictly additive with no breaking impact on v0.1 functionality.
