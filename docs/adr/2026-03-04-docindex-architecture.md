# ADR: docindex Rust Crate Architecture
> Status: Accepted

## Context
A local L0 document indexing layer that preserves original document hierarchy was needed for paper and article ingestion pipelines. Existing tools such as PageIndex depend on the OpenAI API and cannot run fully offline. We need a lightweight Rust indexer combining core algorithms from four papers (RAPTOR, LATTICE, TreeRAG, and T-Retriever).

## Decision
Implement a new 3-module Rust crate, `docindex`, based on the four papers:

| Module | Paper Basis | Core Algorithm |
|--------|-------------|----------------|
| **ingest** | TreeRAG + T-Retriever | Heading-based top-down tree + S2-Entropy chunking |
| **index** | RAPTOR + LATTICE | PCA + GMM collapsed tree + Path Relevance EMA |
| **embed** | — | `ort` ONNX Runtime + `nomic-embed-text-v1.5` |

- **Storage**: SQLite (`rusqlite`) + memory-mapped (`memmap2`) vectors.
- **Embeddings**: Local `ort` (ONNX Runtime) behind an `EmbedProvider` trait.
- **Summarization**: `SummarizeProvider` trait, defaulting in v0.2 to local MLX HTTP inference.

## Rationale
- **Fully local execution**: Zero external API dependencies; ~900 MB peak memory on a 16 GB Apple Silicon laptop.
- **Paper-grounded implementation**: Combines four proven algorithms from published benchmarks.
- **Incremental complexity**: v0.1 (single-layer tree + search) → v0.2 (RAPTOR multi-level tree) → v0.3 (sync/watch/export) → v1.0 (MCP/HTTP server + LATTICE-style EMA traversal).
- **Composable CLI integration**: Standard CLI/JSON interface integrates cleanly with external ingest pipelines, skills, and unified search frontends.
- **References**: RAPTOR (ICLR 2024), LATTICE (arXiv:2510.13217), TreeRAG (ACL 2025), T-Retriever (arXiv:2601.04945).

## Guardrails
- No LLM summarization in v0.1 (embeddings only); `SummarizeProvider` introduced in v0.2.
- UMAP is not implemented; use PCA for dimensionality reduction.
- `ort` is at 2.0 RC — plan to migrate once 2.0 reaches stable.
- Complex multi-column PDF layouts and scanned PDFs are out of scope (plain text extraction only).

## Rejected Alternatives
| Alternative | Revisit Condition |
|-------------|-------------------|
| Fork PageIndex (Python) | If OpenAI API dependency can be cleanly removed with reliable local model quality |
| Zig implementation | If Zig gains mature ML bindings comparable to Rust's `ort` and linear-algebra crates |
| Extend a flat markdown search tool | If it adds native hierarchical tree indexing (currently flat search only) |
| MLX HTTP server for embeddings instead of `ort` | `ort` provides cross-platform support beyond macOS |
