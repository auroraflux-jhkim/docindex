# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed (Library API)
- Migrated crate to Rust edition 2024 (`rust-version = "1.92"`) with `rust-toolchain.toml`, `clippy.toml`, and workspace lints (`unsafe_code = "forbid"`, `clippy::pedantic`, and `unwrap_used`/`expect_used`/`panic` denied in non-test code).
- Replaced `anyhow::Error` across all library modules with typed `docindex::Error` (`thiserror`) and `docindex::ErrorCode`; eliminated stringly-typed CLI error classification and `"already v2"` matching.
- Introduced strongly typed domain primitives (transparent JSON wire format preserved): `DocId`, `NodeId`, `NodeType`, `WatchAction`, `ValidatedQuery`, `SafePath`, `SchemaCommand`, `RepackResult`, and `QuantizedVector`; marked public enums and extensible structs `#[non_exhaustive]` with constructors.
- Switched `DocumentMeta::source_type` and `IndexResult::source_type` from `String` to `SourceType`, `NodeRecord::node_type` from `String` to `NodeType`, `process_watch_event` return type from `Option<String>` to `Option<WatchAction>`, `DocumentTree::root` to return `Option<&DocumentNode>`, `repack_vectors` to return `RepackResult`, and `quant::sq_encode`/`sq_decode` to use `u8` (`QuantizedVector`) directly.
- Removed unused unsafe `Store::mmap_mut` method and dropped the `memmap2`, `bytemuck`, and `anyhow` direct dependencies; narrowed `tokio`, `axum`, and `nalgebra` feature sets.
- Added `DocumentTree::to_node_records`, `Store::get_all_documents_with_mtime`, `api::fuse_rrf`, `index::search::tree_traversal_search_with_vectors`, `index::search::cosine_similarity`, `OrtProvider::resolve_model_path`, `OrtProvider::model_exists`, and `MlxProvider::with_timeout`.

### Performance
- Implemented dual `n × n` Gram matrix PCA when `n < d`, cutting `pca_reduce(100×768 → 20)` and RAPTOR test suite execution by orders of magnitude.
- Precomputed per-cluster GMM EM constants and reused flat scratch buffers to eliminate per-point heap allocations.
- Wrapped SQLite node/summary writes and document deletion in atomic transactions with `prepare_cached` statements and added an index on `nodes(vector_offset)`.
- Eliminated N+1 SQLite queries in `sync_dir` / `bulk_index` and N+1 `vectors.bin` reloads in multi-document `SearchStrategy::Tree` search; reduced `build_tree_json` from `O(N²)` to `O(N)`.
- Switched vector storage to buffered safe I/O with reusable quantization scratch buffers and direct decode-into-buffer loading.

### Fixed
- Offloaded blocking SQLite/parsing/embedding work inside `docindex watch` onto `tokio::task::spawn_blocking`.
- Added default 60 s HTTP timeout on `MlxProvider` and graceful Ctrl-C shutdown on `serve_http`.
- Eliminated a latent slice-alignment panic (`bytemuck::cast_slice` on `Vec<u8>`) in `repack_vectors`.

### Dependencies
- Upgraded direct dependencies to their latest stable releases: `tokenizers` `0.21.4` → `0.23.2`, `pulldown-cmark` `0.12.2` → `0.13.6`, `nalgebra` `0.33.3` → `0.35.0`, `reqwest` `0.12.28` → `0.13.5` (default `rustls`), `notify` `8.2.2` → `9.0.0`, and `notify-debouncer-full` `0.7.0` → `0.8.0` (plus `clap` manifest constraint `4.5` → `4.6` matching `4.6.10`); refreshed `Cargo.lock` via `cargo update`.
- Kept `ort` pinned at `=2.0.0-rc.12` (no stable `ort 2.0` release yet) and MSRV at `rust-version = "1.92"` (verified via `cargo +1.92.0 check --all-targets`).
- Upgraded `actions/checkout` from `v4` to `v7` (Node 24 runtime) across all jobs in `.github/workflows/ci.yml`.

## [0.2.0] - 2026-12-07

### Added
- Initial public open-source release under the MIT License.
- Markdown (`.md`, `.markdown`) and PDF (`.pdf`) ingestion into hierarchical document trees stored in SQLite (`index.db`) with FTS5 full-text search.
- Local ONNX Runtime (`ort`) embeddings with per-vector int8 scalar quantization (`vectors.bin` v2) and `repack` migration from legacy v1 float32 files, plus automatic fallback to SQLite FTS5 BM25 when no model is installed.
- Hybrid retrieval combining vector cosine similarity and SQLite FTS5 BM25 via Reciprocal Rank Fusion (`k = 60`).
- CLI commands: `index`, `sync`, `bulk`, `watch`, `search`, `tree`, `export`, `info`, `schema`, `repack`, and `serve`.
- MCP (stdio) and HTTP (`GET /search`, `GET /info`) server modes.
- Library-level RAPTOR-style PCA + diagonal-covariance GMM clustering (`bic_sweep`, soft membership responsibilities, recursive `ClusterTree::build`) and EMA tree-traversal search (`strategy=tree`).
- Input hardening against path traversal, ASCII control characters, and overly long queries, with structured JSON errors on `stderr`.
- Automated CI checks for formatting, Clippy, tests, MSRV (`1.92.0`), and `cargo-deny` (licenses, bans, sources, advisories).

### Security
- Upgraded `rusqlite` to `0.43` (`libsqlite3-sys 0.40`, bundled SQLite), clearing `RUSTSEC-2026-0459`.
- Upgraded `rmcp` to `3.12` (adapted `ServerHandler::get_info` to `ServerConfig` and disabled the unused default `chrono` feature), clearing `RUSTSEC-2026-0462` and removing the unmaintained `chrono` (`RUSTSEC-2026-0543`) transitive dependency.
- Upgraded `pdf-extract` to `0.12` (`lopdf 0.42`), clearing `RUSTSEC-2026-0187`.
- Removed all RustSec vulnerability ignores from `deny.toml` (`cargo audit` reports zero vulnerabilities).
