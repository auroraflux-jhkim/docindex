# ADR: RRF Hybrid Search

- Status: Accepted
- Date: 2026-03-12

## Context

Previously, `docindex` search treated vector cosine similarity and FTS5 BM25 as mutually exclusive.
When an embedding model was present, FTS5 was never queried, causing exact keyword matches to be missed.
In the FTS5-only fallback path, BM25 scores were discarded and hardcoded to `1.0`.

## Decision

Always combine vector search and FTS5 full-text search using Reciprocal Rank Fusion (RRF):

- Formula: `rrf_score = 1 / (k + rank_vec) + 1 / (k + rank_fts)` with `k = 60` (Cormack et al., SIGIR 2009).
- Use `bm25(nodes_fts, 5.0, 1.0)` in SQLite FTS5 so title matches receive 5x weight over body content.
- Results present in only one signal receive a fallback rank of `top_k * 2 + 1` (partial score).
- When no embedding model or vectors are available, fall back to FTS5-only search while preserving actual negated BM25 scores.

## Alternatives Considered

1. **Weighted sum (`α * cosine + β * bm25`)**: Requires cross-signal score normalization, adding tuning complexity.
2. **Status quo**: Keyword search quality remains poor when vectors are enabled.
3. **Custom BM25 implementation**: Unnecessary because SQLite FTS5 already provides built-in BM25 ranking.

## Impact

- Modified files: `store.rs` (`search_fts` signature and SQL), `api.rs` (`search_query` RRF fusion logic).
- New dependencies: None.
- Backward compatibility: `SearchResult` struct is unchanged; only `score` values reflect RRF (or BM25 in FTS-only mode).
