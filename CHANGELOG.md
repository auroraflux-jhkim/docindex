# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
