# docindex

A local document indexer for Markdown and PDF files with hierarchical tree storage, hybrid semantic + full-text search, and MCP/HTTP server modes. Everything runs locally as a single Rust binary.

## Why

Flat chunk search loses the structure of long documents. `docindex` parses Markdown headings and PDF text into a hierarchical tree stored in SQLite, embeds nodes locally with an ONNX model, and combines vector similarity with SQLite FTS5 BM25 via Reciprocal Rank Fusion (RRF). It also includes RAPTOR-style PCA/GMM clustering, BIC cluster selection, and EMA tree-traversal search in its Rust library and server APIs. Everything stays on your machine.

## Features

- Indexes `.md`, `.markdown`, and `.pdf` files
- Local embeddings via ONNX Runtime (`ort`), defaulting to `nomic-embed-text-v1.5` (falls back to SQLite FTS5 keyword search if no model is installed)
- Hybrid retrieval: vector cosine similarity + SQLite FTS5 BM25 (5x title weight), merged with Reciprocal Rank Fusion (`k = 60`)
- Hierarchical document trees (`tree`, `export`) plus library-level RAPTOR-style PCA + diagonal-covariance GMM clustering (`bic_sweep`, soft membership responsibilities, recursive `ClusterTree::build`)
- Collapsed-tree search by default, with EMA tree traversal (`strategy=tree`) available in the HTTP API, MCP `search` tool, and Rust library
- Incremental `sync` (non-recursive), recursive `bulk` indexing (loads the model once), and `watch` for automatic re-indexing (500 ms debounce)
- Per-vector int8 scalar quantization in `vectors.bin` (~4x smaller than raw `f32`), with `repack` to migrate legacy v1 files
- MCP (stdio) and HTTP server modes (`serve --mcp`, `--http`, or `--all`)
- Input hardening against path traversal, control characters, and queries over 500 characters; structured JSON errors with stable codes

## Status

- **CLI indexing & search**: Stable for Markdown/PDF parsing, SQLite + quantized vector storage, RRF hybrid search, `sync`/`bulk`/`watch`, and MCP/HTTP serving.
- **Experimental / library-only features**: RAPTOR recursive summarization (`ClusterTree::build`, `MlxProvider`) and BIC cluster selection (`bic_sweep`) are currently available via the Rust library API rather than CLI flags. Tree-traversal search (`strategy=tree`) is exposed through the HTTP API, MCP tool, and Rust library (CLI `search` uses collapsed hybrid search).
- **Dependencies**: `ort` is currently pinned to `2.0.0-rc.12`. PDF ingestion performs plain-text extraction (`pdf-extract`); scanned PDFs and complex multi-column layouts are not supported.

## Install

Requires Rust 1.92+ (edition 2024, verified in CI on `1.92.0`; development toolchain pinned to `stable` with `rustfmt` and `clippy` via `rust-toolchain.toml`).

```bash
cargo install --path .
```

### Embedding model setup (optional — required for semantic/hybrid search)

Download an ONNX embedding model using the Hugging Face CLI (`huggingface_hub`) to the default path (`~/.docindex/models/nomic-embed-text-v1.5`):

```bash
hf download nomic-ai/nomic-embed-text-v1.5 onnx/model.onnx tokenizer.json \
  --local-dir ~/.docindex/models/nomic-embed-text-v1.5
```

You can also pass a custom model directory to commands with `--model <MODEL>`. Without an embedding model, `docindex` automatically falls back to SQLite FTS5 BM25 search.

### Platform notes (ONNX Runtime)

- **Linux, Windows, and Apple Silicon macOS**: `ort` automatically downloads prebuilt ONNX Runtime binaries during `cargo build`.
- **Intel macOS (`x86_64-apple-darwin`)**: `ort` does not publish prebuilt binaries for Intel macOS, so `docindex` builds with dynamic loading (`ort/load-dynamic`). Install ONNX Runtime (for example, `brew install onnxruntime`) and point `ORT_DYLIB_PATH` to `libonnxruntime.dylib` at runtime to use ONNX embeddings.

## Usage

Global option:

- `--db <DB>` — Path to the data directory (default: `~/.docindex`)

### Indexing & syncing

```bash
# Index a single Markdown or PDF file
docindex index path/to/file.md

# Sync top-level files in a directory (non-recursive; re-indexes changed files, removes deleted ones)
docindex sync ~/notes
docindex sync ~/notes --dry-run

# Bulk-index one or more directories recursively (loads the model once)
docindex bulk ~/notes ~/papers
docindex bulk ~/notes --dry-run

# Watch a directory recursively and auto-index changes
docindex watch ~/notes
```

### Searching & inspecting

```bash
# Search (compact JSON: node_index + score; default --top 5)
docindex search "attention mechanism"

# Search with enriched JSON (content, title, path, doc_id, node_id, score)
docindex search "attention mechanism" --top 10 --json

# Inspect a document's tree structure
docindex tree 1 --depth 2

# Export the full document tree as JSON
docindex export 1

# Show database statistics (documents, nodes, vectors, db_dir)
docindex info

# Print JSON Schema for tool/subcommand parameters ("search", "info")
docindex schema --list
docindex schema search

# Migrate legacy v1 raw f32 vectors.bin to v2 int8 scalar-quantized format
docindex repack
```

### Server mode (MCP & HTTP)

```bash
docindex serve --mcp                     # MCP server over stdio
docindex serve --http --port 8400        # HTTP server (default port: 8400)
docindex serve --all --port 8400         # Both MCP (stdio) and HTTP
```

HTTP endpoints (listens on `127.0.0.1:<port>` by default; pass `--host 0.0.0.0` to expose it on your network, which has no built-in authentication):

- `GET /search?q=<query>&top=5&strategy=collapsed` (`strategy` accepts `collapsed` or `tree`)
- `GET /info`

MCP tools:

- `search` — parameters: `query` (string), `top` (optional integer, default `5`), `strategy` (optional `"collapsed"` | `"tree"`)
- `info` — returns document, node, and vector counts

### Error format

Errors are written to `stderr` as JSON (`{"error":"...","code":"CODE"}`) with exit code `1`. Error codes: `VALIDATION_FAILED`, `NOT_FOUND`, `DB_ERROR`, `INTERNAL_ERROR`.

## Design Notes

Architecture Decision Records and specifications are in [`docs/adr/`](docs/adr/) and [`docs/specs/`](docs/specs/), covering the initial architecture, RAPTOR tree clustering, sync/watch, MCP/HTTP serving, RRF hybrid search, and vector compression.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo test --doc
cargo deny check
cargo audit
```

Tests that require a local `nomic-embed-text-v1.5` model skip gracefully when the model is not present. Tests that require a running local `mlx_lm.server` are marked `#[ignore]`.

## License

MIT — see [`LICENSE`](LICENSE).

## Trademarks

`docindex` is an independent open-source project and is not affiliated with, sponsored by, or endorsed by Apple, Hugging Face, Nomic, Microsoft / ONNX Runtime, or any other third-party organizations mentioned in this documentation. All product names and trademarks are the property of their respective owners.
