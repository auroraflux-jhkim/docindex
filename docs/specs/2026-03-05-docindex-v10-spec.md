# Spec: docindex v1.0 — MCP/HTTP Server, BIC Sweep, and Tree Traversal

- Date: 2026-03-05
- Status: Completed
- ADR: `docs/adr/2026-03-05-docindex-v10.md`
- Version: v1.0

## Goal

Evolve `docindex` from a CLI tool into a local search service:
- MCP and HTTP servers for AI tools and local clients
- BIC sweep for automatic cluster count selection
- Soft membership for responsibility-weighted tree summarization
- Tree traversal search using EMA path scoring

## Scope

### In Scope
- MCP server (`rmcp`): `search` and `info` tools over stdio transport
- HTTP API (`axum`): `GET /search` and `GET /info`
- `serve` subcommand: `--mcp`, `--http`, and `--all` modes (default port `8400`)
- BIC sweep (`bic_sweep()`), while retaining `default_k()`
- Soft membership (`GmmResult.responsibilities` consumed in `tree.rs`)
- Tree traversal search (`SearchStrategy::Tree` with EMA path score)
- Core logic extraction into `src/api.rs` shared by CLI, MCP, and HTTP

### Out of Scope (v1.1+)
- Authentication / multi-user support
- Cloud deployment (Docker / Kubernetes)
- Persisting GMM parameters for query-time cluster routing
- Full LLM-guided LATTICE traversal
- UMAP preprocessing (retain PCA)

## Architecture

```
[docindex serve --mcp]          [docindex serve --http]
    ↓ stdio                         ↓ TCP :8400
rmcp ServerHandler              axum Router
    ↓                               ↓
    └──────── src/api.rs ────────────┘
              ↓            ↓
         Store::open()  OrtProvider
              ↓            ↓
         index.db      vectors.bin
```

```
[BIC Sweep]
vectors → PCA (20-dim) → bic_sweep(k = 1..=min(50, N))
    ↓
For each k: gmm_cluster(vectors, k, 100) → log_likelihood
    ↓
BIC(k) = -2 * LL + (2 * k * dim + k - 1) * ln(n) → argmin(BIC)

[Soft Membership]
gmm_cluster() → GmmResult { assignments, responsibilities, log_likelihood }
    ↓
tree.rs: include chunks with responsibility >= 0.1 ordered by weight

[Tree Traversal Search]
query_vec → top level cosine → descend to children
    ↓
path_score = alpha * parent_score + (1 - alpha) * node_cosine
    ↓
Return top-k leaf nodes sorted by path_score
```

## File Changes

| File | Change |
|------|--------|
| `Cargo.toml` | Added `rmcp` (1.x, `server`, `transport-io`), `axum` 0.8, `tower` (dev) |
| `src/api.rs` | New — `search_query()`, `index_file()`, `sync_dir()`, `get_info()`, `export_tree()` |
| `src/mcp.rs` | New — `rmcp` `ServerHandler` with `search` and `info` tools |
| `src/http.rs` | New — `axum` router with `GET /search` and `GET /info` |
| `src/cli.rs` | Refactored into a thin wrapper calling `api.rs` |
| `src/lib.rs` | Exported `api`, `mcp`, and `http` modules |
| `src/index/gmm.rs` | Added `bic_sweep()`, `responsibilities`, and `log_likelihood` |
| `src/index/search.rs` | Added `tree_traversal_search()` and `SearchStrategy` enum |
| `src/index/tree.rs` | Updated to consume soft membership responsibilities |
| `src/store.rs` | Added `vector_slice_from()` helper for tree traversal |
| `src/index/mod.rs` | Re-exported new public items |

## Design Details

### `api.rs` — Core Business Logic

Functions in `api.rs` are synchronous (blocking); async MCP and HTTP handlers invoke them via `tokio::task::spawn_blocking()`.

```rust
pub fn search_query(
    db_dir: &Path,
    model_dir: &Path,
    query: &str,
    top_k: usize,
    strategy: SearchStrategy,
) -> Result<Vec<SearchResult>>

pub fn index_file(path: &Path, db_dir: &Path, model_dir: &Path) -> Result<IndexResult>
pub fn sync_dir(dir: &Path, db_dir: &Path, model_dir: &Path) -> Result<SyncResult>
pub fn get_info(db_dir: &Path) -> Result<InfoResult>
pub fn export_tree(doc_id: i64, db_dir: &Path) -> Result<serde_json::Value>
```

### `mcp.rs` — MCP Server

Uses `rmcp`'s `#[tool_router]` + `ToolRouter<Self>` + `#[tool_handler]` pattern to expose:
- `search(query, top?, strategy?)` — searches indexed documents and returns JSON results.
- `info()` — returns document, node, and vector counts.

### `http.rs` — HTTP Server

- `GET /search?q=<query>&top=5&strategy=collapsed` (supports `strategy=collapsed|tree`)
- `GET /info`

### `gmm.rs` — BIC Sweep

```rust
pub struct GmmResult {
    pub assignments: Vec<usize>,
    pub responsibilities: Vec<Vec<f64>>,
    pub n_clusters: usize,
    pub log_likelihood: f64,
}

/// vectors: PCA-reduced vectors (typically 20-dim); dim = vectors[0].len().
pub fn bic_sweep(
    vectors: &[Vec<f32>],
    k_min: usize,
    k_max: usize,
    max_iter: usize,
) -> GmmResult
```
Sweeps `k_min..=k_max`, computes `BIC(k) = -2 * log_likelihood + (2 * k * dim + k - 1) * ln(n)`, and returns the `GmmResult` with the lowest BIC.

### `search.rs` — Tree Traversal

```rust
pub enum SearchStrategy {
    Collapsed, // Default: flat cosine across all nodes
    Tree,      // Top-down traversal with EMA path score
}

pub fn tree_traversal_search(
    query_vec: &[f32],
    store: &Store,
    doc_id: i64,
    top_k: usize,
    alpha: f32, // EMA weight (default 0.5)
) -> Result<Vec<SearchResult>>
```

### `serve` Subcommand (`src/cli.rs`)

```rust
Serve {
    /// MCP stdio mode
    #[arg(long)]
    mcp: bool,
    /// HTTP mode
    #[arg(long)]
    http: bool,
    /// Bind all (MCP + HTTP)
    #[arg(long)]
    all: bool,
    /// HTTP port
    #[arg(long, default_value = "8400")]
    port: u16,
    /// ONNX model directory
    #[arg(long)]
    model: Option<PathBuf>,
}
```
Note: If none of `--mcp`, `--http`, or `--all` is specified, `serve` exits with a usage error.

## Executable DoD

- [x] #1 `cargo build` succeeds with `rmcp` and `axum`
- [x] #2 `api.rs` separates core logic from CLI with no regressions
- [x] #3 BIC sweep (`cargo test --test test_bic`)
- [x] #4 Soft membership (`cargo test --test test_soft_membership`)
- [x] #5 Tree traversal search (`cargo test --test test_tree_traversal`)
- [x] #6 HTTP API (`cargo test --test test_http`)
- [x] #7 MCP server (`cargo test --test test_mcp`)
- [x] #8 `serve` subcommand (`cargo test --test test_serve`)
- [x] #9 No v0.3 regressions (`cargo test`)

## Review Checklist

- [x] BIC sweep selects an appropriate `k` distinct from `default_k(n)` when warranted
- [x] Soft membership improves cluster summary coverage over hard assignment
- [x] Tree traversal leverages parent context for hierarchical queries
- [x] MCP `search` matches CLI `docindex search --json`
- [x] HTTP `/search` latency stays under 100 ms (excluding model loading)
