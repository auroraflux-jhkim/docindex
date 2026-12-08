# Spec: RRF Hybrid Search

- Status: Accepted
- ADR: `docs/adr/2026-03-12-rrf-hybrid-search.md`

## Overview

Run vector cosine search and SQLite FTS5 BM25 search together and merge results via Reciprocal Rank Fusion (RRF) to improve both semantic and exact-keyword retrieval quality.

## Changes

### 1. `store.rs` — `search_fts` Signature Update

```rust
// Before
pub fn search_fts(&self, query: &str) -> Result<Vec<i64>>

// After — returns (node_id, positive BM25 score)
pub fn search_fts(&self, query: &str, limit: usize) -> Result<Vec<(i64, f32)>>
```

SQL update:
```sql
-- Before
SELECT rowid FROM nodes_fts WHERE nodes_fts MATCH ?1 ORDER BY rank LIMIT 20

-- After — negate bm25() so higher is better, with 5x title boost
SELECT rowid, -bm25(nodes_fts, 5.0, 1.0) as score
FROM nodes_fts WHERE nodes_fts MATCH ?1
ORDER BY score DESC LIMIT ?2
```

> **Note**: SQLite's `bm25()` returns negative numbers (more negative = more relevant). Negating with `-bm25()` converts scores to positive values suitable for `ORDER BY score DESC`.

### 2. `api.rs` — `search_query` RRF Fusion

Applies equally to both `Collapsed` and `Tree` strategies:

When vectors and an embedding model are available:
1. Run vector search → `vec_results: Vec<SearchResult>`.
2. Run FTS5 search → `fts_results: Vec<(i64, f32)>` with `limit = top_k * 2`.
   - If FTS5 `MATCH` fails due to query syntax errors, treat `fts_results` as empty (fall back cleanly to vector-only).
3. Compute RRF scores:
   - Map vector ranks: `{node_id → 1-based rank}`.
   - Map FTS ranks: `{node_id → 1-based rank}`.
   - For every `node_id` in the union: `rrf = 1 / (k + rank_vec) + 1 / (k + rank_fts)`.
   - Missing entries receive a fallback rank of `top_k * 2 + 1`.
4. Sort descending by RRF score and truncate to `top_k`.
5. Assign the RRF score to `SearchResult.score`.

When no embedding model or vectors are available:
- Run FTS5-only search and pass through the positive BM25 score directly (instead of a hardcoded `1.0`).

### 3. Constants (`f32`)

```rust
const RRF_K: f32 = 60.0;          // Standard IR literature value (Cormack et al., 2009)
const FTS_TITLE_WEIGHT: f32 = 5.0;
const FTS_CONTENT_WEIGHT: f32 = 1.0;
```

### 4. FTS `MATCH` Error Handling

If SQLite FTS5 rejects a query containing special syntax characters (e.g., unmatched quotes `"`, `*`, parentheses), `store.search_fts()` logs a warning and returns `Ok(vec![])` rather than failing the request.

## Executable DoD

- [x] #1 `search_fts` returns `(node_id, bm25_score)` tuples with positive scores (`test_rrf_hybrid`)
- [x] #2 Vector + FTS5 results are fused via RRF so documents ranked high in both signals win (`test_rrf_hybrid`)
- [x] #3 FTS5-only fallback returns actual positive BM25 scores (`test_rrf_hybrid`)
- [x] #4 Both `Collapsed` and `Tree` strategies work with RRF without regressions (`test_search_e2e`)
- [x] #5 Malformed FTS query syntax falls back gracefully without panicking or erroring (`test_rrf_hybrid`)

## Review Checklist

- [x] `RRF_K = 60.0` matches Cormack et al. (SIGIR 2009)
