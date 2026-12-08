# Spec: docindex v0.2 — RAPTOR Recursive Tree

- Date: 2026-03-05
- Status: Completed (v0.2)
- ADR: `docs/adr/2026-03-05-docindex-v02-raptor.md`
- Version: v0.2

## Goal

Reduce leaf chunk embeddings via PCA, cluster them with a Gaussian Mixture Model (GMM), summarize each cluster with an LLM, and recursively build higher-level summary nodes to improve retrieval recall across abstraction levels.

## Scope

### In Scope
- Direct PCA (768 → 20) implementation using `nalgebra`
- Direct diagonal-covariance GMM EM clustering implementation
- Recursive `ClusterTree::build` (terminates when node count `<= 11`)
- `MlxProvider` (`mlx_lm.server` HTTP client via `reqwest`)
- `H_semantic` term in `Chunker` (cosine discontinuity between adjacent segments)
- Store summary nodes in SQLite/vectors and include them in search

### Out of Scope (v0.3 / v1.0)
- `sync` / `watch` / `export` CLI commands
- BIC sweep
- Soft membership

## Architecture

```
[Leaf chunks] ─→ embed (768-dim)
    ↓
PCA (768 → 20) ─→ GMM (k = ceil(n / 5))
    ↓
Concatenate cluster texts ─→ mlx_lm.server summary
    ↓
[Summary node] ─→ embed (768-dim) ─→ save to store
    ↓
n_summary > 11? ─→ recurse (PCA → GMM → summarize)
    ↓ (<= 11)
Done → full tree stored in SQLite + vectors.bin
```

## File Changes

| File | Change |
|------|--------|
| `Cargo.toml` | Added `nalgebra`, `reqwest` |
| `src/index/tree.rs` | Implemented `ClusterTree::build` (PCA + GMM + recursion) |
| `src/index/pca.rs` | New file — direct PCA implementation |
| `src/index/gmm.rs` | New file — direct GMM EM implementation |
| `src/embed/provider.rs` | Implemented `MlxProvider` |
| `src/ingest/chunker.rs` | Added `H_semantic` term |
| `src/index/mod.rs` | Exported `pca` and `gmm` modules |

## Design Details

### PCA (`src/index/pca.rs`)

```rust
pub fn pca_reduce(vectors: &[Vec<f32>], target_dim: usize) -> Vec<Vec<f32>>
```
1. Mean-center input vectors.
2. Compute covariance matrix `X^T * X / n`.
3. Compute `nalgebra::linalg::SymmetricEigen` and select the top `target_dim` eigenvectors.
4. Project `X_centered * eigenvectors`.

### GMM (`src/index/gmm.rs`)

```rust
pub struct GmmResult {
    pub assignments: Vec<usize>,
    pub responsibilities: Vec<Vec<f64>>,
    pub n_clusters: usize,
    pub log_likelihood: f64,
}

pub fn gmm_cluster(vectors: &[Vec<f32>], k: usize, max_iter: usize) -> GmmResult
```
1. Deterministic K-means++ initialization.
2. E-step: Compute log-space responsibilities per point.
3. M-step: Update means, diagonal variances, and mixing weights.
4. Stop on log-likelihood convergence (`< 1e-6`) or `max_iter`.
5. Compute hard assignments via `argmax`.

### `ClusterTree` (`src/index/tree.rs`)

```rust
impl ClusterTree {
    pub fn build(
        leaf_records: &[NodeRecord],
        embedder: &mut dyn EmbedProvider,
        summarizer: &dyn SummarizeProvider,
        store: &mut Store,
        doc_id: i64,
    ) -> Result<Vec<NodeRecord>>
}
```
1. Embed current level nodes and reduce 768 → 20 via PCA.
2. Cluster with `GMM(k = ceil(n / 5))`.
3. Summarize each cluster with `summarizer.summarize()`.
4. Embed each summary and append vectors to `store`.
5. Save summary `NodeRecord` entries (`node_type = "summary"`, `level = max_leaf_level + 1`).
6. Recurse while `summary_records.len() > 11`.

### `MlxProvider` (`src/embed/provider.rs`)

```rust
pub struct MlxProvider {
    base_url: String, // default: http://localhost:11481
}

impl SummarizeProvider for MlxProvider {
    fn summarize(&self, texts: &[&str]) -> Result<String>
}
```
- Blocking `reqwest` POST to `/v1/chat/completions`.
- Prompt: `"Write a summary of the following, including as many key details as possible: {context}"`.
- Default model: `mlx-community/Qwen2.5-0.5B-Instruct-4bit`.

### `H_semantic` (`src/ingest/chunker.rs`)

Extends `structural_entropy` with an optional semantic discontinuity term:
```
H_total = alpha * w_heading + beta * w_length + gamma * w_semantic
```
- `w_semantic`: `1.0 - cosine_similarity(emb[i - 1], emb[i])` for adjacent segments.
- `Chunker::with_semantic(min_chunk_size, gamma)` enables semantic weighting.
- When no embeddings are provided, `w_semantic = 0.0`.

## Executable DoD

- [x] #1 `cargo build` succeeds with `nalgebra` and `reqwest`
- [x] #2 PCA 768 → 20 dimensionality reduction (`test_raptor`: `test_pca_*`)
- [x] #3 GMM clustering convergence (`test_raptor`: `test_gmm_*`)
- [x] #4 `MlxProvider` summarization against local `mlx_lm.server` (`test_raptor_tree`: `--ignored`)
- [x] #5 `ClusterTree::build` recursive tree construction (`test_raptor_tree`)
- [x] #6 Summary nodes persisted with `node_type = "summary"` (`test_raptor`)
- [x] #7 Summary nodes included in search (`test_raptor_tree`)
- [x] #8 `H_semantic` chunker tests (`test_chunker`)
- [x] #9 No v0.1 regressions (`cargo test`)

## Review Checklist

- RAPTOR tree depth scales reasonably with document size (1–3 levels)
- Summary text preserves key concepts from source chunks
- PCA + GMM groups semantically similar chunks together
