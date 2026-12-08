# Spec: docindex — Lightweight Rust Document Indexer
> Status: Completed (v0.1)
> ADR: `docs/adr/2026-03-04-docindex-architecture.md`
> Scope: Full

---

## 1. Overview

### 1.1 Purpose
An L0 document indexer that preserves the original hierarchical structure of papers and articles in local document pipelines. It replaces cloud-dependent indexers (such as OpenAI-backed PageIndex) with a fully local Rust binary offering CLI, library, and MCP/HTTP interfaces.

Incremental roadmap: v0.1 (parsing + search) → v0.2 (RAPTOR multi-level tree) → v0.3 (sync/watch/export + unified search) → v1.0 (MCP/HTTP server + EMA tree traversal).

### 1.2 Key Findings

| Finding | Impact |
|---------|--------|
| PageIndex depends on the OpenAI API and cannot run locally | Build `docindex` from scratch in Rust |
| No existing L0 hierarchical document store in the pipeline | Purely additive, non-breaking introduction |
| `ort` 2.0.0-rc.12 supports CoreML | Native acceleration on Apple Silicon |
| `linfa-clustering` has GMM but no UMAP | Use PCA for dimensionality reduction instead |
| `pulldown-cmark` is sufficient for Markdown heading parsing | No `tree-sitter` dependency required |
| Downstream ingestors cannot call MCP directly | Provide a clean JSON CLI interface |

### 1.3 Design Decision: Module Layout (D1)

| Item | Details |
|------|---------|
| Structure | 3 core modules: `ingest` / `index` / `embed`, plus `store.rs` |
| Rationale | Natural data-flow boundaries: parser + chunker in `ingest`, tree + search in `index` |

```
docindex/
├── src/
│   ├── ingest/          # TreeRAG parser + T-Retriever chunker
│   │   ├── mod.rs
│   │   ├── parser.rs    # Markdown headings / PDF text → tree nodes
│   │   └── chunker.rs   # S2-Entropy boundary detection
│   ├── index/           # RAPTOR tree + LATTICE search
│   │   ├── mod.rs
│   │   ├── tree.rs      # PCA + GMM clustering + summarization (v0.2)
│   │   └── search.rs    # Collapsed tree + EMA traversal (v1.0)
│   ├── embed/           # ort ONNX + provider traits
│   │   ├── mod.rs
│   │   └── provider.rs  # EmbedProvider trait + OrtProvider
│   ├── store.rs         # SQLite + mmap vectors
│   ├── cli.rs           # clap subcommands
│   └── lib.rs           # Public API
├── tests/
│   ├── unit/
│   └── integration/
├── Cargo.toml
└── docs/
```

| Alternative | Revisit Condition |
|-------------|-------------------|
| 5 modules (1:1 per paper) | Split if circular dependencies arise between modules |
| 2 minimal modules (`core` + `embed`) | Split if a single file exceeds 1,000 lines |

### 1.4 Design Decision: Storage (D2)

| Item | Details |
|------|---------|
| Metadata / tree | SQLite (`rusqlite`, bundled) |
| Vectors | Memory-mapped binary file (`memmap2`) |
| Default directory | `~/.docindex/` |

```
~/.docindex/
├── index.db             # SQLite: document metadata + tree nodes
├── vectors.bin          # mmap: contiguous vector store
└── models/              # ONNX model cache
    └── nomic-embed-text-v1.5/
```

SQLite schema:
```sql
CREATE TABLE documents (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    title TEXT,
    source_type TEXT,  -- 'markdown' | 'pdf'
    indexed_at TEXT NOT NULL,
    chunk_count INTEGER DEFAULT 0
);

CREATE TABLE nodes (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER REFERENCES documents(id),
    parent_id INTEGER REFERENCES nodes(id),
    level INTEGER NOT NULL,       -- tree depth (0 = root)
    node_type TEXT NOT NULL,      -- 'section' | 'chunk' | 'summary'
    title TEXT,                   -- section title (if any)
    content TEXT NOT NULL,
    start_offset INTEGER,
    end_offset INTEGER,
    vector_offset INTEGER,        -- index offset in vectors.bin
    vector_dim INTEGER DEFAULT 768
);

CREATE INDEX idx_nodes_doc ON nodes(doc_id);
CREATE INDEX idx_nodes_parent ON nodes(parent_id);
CREATE VIRTUAL TABLE nodes_fts USING fts5(title, content, content=nodes, content_rowid=id);
```

| Alternative | Revisit Condition |
|-------------|-------------------|
| SQLite BLOB vectors | If document counts stay under 1,000 and mmap is unnecessary |
| `redb` (pure-Rust KV) | If SQL queries and FTS5 are no longer needed |

### 1.5 Design Decision: Embeddings (D3)

| Item | Details |
|------|---------|
| Default | `ort` 2.0 + `nomic-embed-text-v1.5` ONNX |
| Abstraction | `EmbedProvider` trait |
| CoreML | Optional CoreML execution provider on macOS |
| Memory | ~500 MB peak (~200 MB with int8 quantization) |

```rust
pub trait EmbedProvider: Send + Sync {
    fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;
    fn dim(&self) -> usize;
}

pub struct OrtProvider {
    session: ort::session::Session,
    tokenizer: tokenizers::Tokenizer,
}
```

| Alternative | Revisit Condition |
|-------------|-------------------|
| MLX HTTP server | Only supports macOS; `ort` is cross-platform |
| Cloud embedding API | If offline operation is no longer required |
| `candle` (pure Rust) | If a lighter-weight native Rust alternative is preferred over `ort` |

### 1.6 Design Decision: S2-Entropy Chunking (D5)

| Item | Details |
|------|---------|
| v0.1 | `H_structural` only (heading level transitions + paragraph length deviation) |
| v0.2 | `+ H_semantic` (embedding cosine discontinuity), `lambda = 1.0..1.5` |
| Formula | `H = H_structural + lambda * H_semantic` |

`H_structural` computation:
```
H_structural(G; alpha) = sum over paragraph boundaries:
  w_heading * |heading_level_change| + w_length * |length_deviation|
```

Boundary selection: split at local maxima (peaks) of the entropy curve.

| Alternative | Revisit Condition |
|-------------|-------------------|
| Fixed token-count splitting (512) | If preserving section hierarchy is unnecessary |
| LLM-based segmentation | If accuracy outweighs cost and latency |

### 1.7 Design Decision: RAPTOR Tree (D6)

| Item | Details |
|------|---------|
| v0.2 | PCA (768 → 20 dim) + GMM clustering → LLM summary → recursive clustering |
| Summarization | `SummarizeProvider` trait; default local MLX server |
| Stopping criterion | Single cluster or node count below threshold |

```rust
pub trait SummarizeProvider: Send + Sync {
    fn summarize(&self, texts: &[&str]) -> Result<String>;
}
```

| Alternative | Revisit Condition |
|-------------|-------------------|
| Extractive representative sentences without LLM | If LLM latency or complexity is too high |
| Cloud LLM summarization | If offline operation is no longer required |

### 1.8 Design Decision: Search Strategy (D7)

| Item | Details |
|------|---------|
| v0.1 | Collapsed tree: cosine similarity across all nodes → top-K |
| v1.0 | `+ Path Relevance EMA`: `score = alpha * parent + (1 - alpha) * local` |
| v1.0 | Tree traversal across hierarchy levels |

v0.1 search flow:
```
query → embed(query) → cosine_similarity(query_vec, all_node_vecs)
      → top_K nodes → return {node, score, path}
```

| Alternative | Revisit Condition |
|-------------|-------------------|
| Flat BM25 + vector hybrid only | If document hierarchy is unnecessary |
| Layer-by-layer traversal only | If collapsed tree recall is insufficient |

### 1.9 Design Decision: CLI Interface (D8)

```
docindex index <path>           # Index an MD/PDF file
docindex search <query>         # Search indexed sections
docindex tree <doc-id>          # Show document tree structure
docindex info                   # Show DB statistics
docindex sync <dir>             # Re-index a directory (v0.3)
docindex watch <dir>            # Watch directory for changes (v0.3)
docindex export <doc-id>        # Export tree structure as JSON (v0.3)

Common flags:
  --json                        # Enriched JSON output (search)
  --db <path>                   # Data directory (default: ~/.docindex)
  --top <N>                     # Max search results (default: 5)
  --model <path>                # ONNX model directory
```

### 1.10 Design Decision: External Search Integration (D9)

External unified-search frontends can invoke `docindex search --json` as a structured document source (v0.3):

```
unified-search("attention mechanism")
  → Keyword / entity store
  → Graph / ontology store
  → docindex search --json (structural documents)
  → merged, ranked results
```

Document ingestion pipeline:
```
ingest → docindex index paper.pdf (L0 structural index)
       → downstream metadata & summary store
```

### 1.11 Build Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Rust | 1.82+ | Compiler |
| ONNX Runtime | 1.17+ (`ort` auto-download or system dylib) | Local embeddings |
| poppler (`pdftotext`) | 24+ | Optional fallback if `pdf-extract` struggles on a PDF |

`nomic-embed-text-v1.5` ONNX model: downloaded to `~/.docindex/models/nomic-embed-text-v1.5`.

---

## 2. Architecture

### 2.1 Component Diagram

```
┌──────────────────────────────────────────────────┐
│                    CLI (clap)                    │
│  index | search | tree | info | sync | watch     │
├──────────────────────────────────────────────────┤
│                  lib.rs / api.rs                 │
│  index_file() → search_query() → export_tree()   │
├──────────┬──────────┬────────────────────────────┤
│  ingest/ │  index/  │  embed/                    │
│ ┌──────┐ │ ┌──────┐ │ ┌───────────┐              │
│ │parser│ │ │ tree │ │ │EmbedProv. │              │
│ │  .rs │ │ │  .rs │ │ │  trait    │              │
│ └──┬───┘ │ └──┬───┘ │ ├───────────┤              │
│ ┌──┴───┐ │ ┌──┴───┐ │ │OrtProvider│              │
│ │chunk-│ │ │search│ │ │ (nomic)   │              │
│ │er.rs │ │ │  .rs │ │ └───────────┘              │
│ └──────┘ │ └──────┘ │                            │
├──────────┴──────────┴────────────────────────────┤
│              store.rs (SQLite + mmap)            │
│  ┌──────────┐  ┌──────────┐                      │
│  │ index.db │  │vectors.bin│                     │
│  └──────────┘  └──────────┘                      │
└──────────────────────────────────────────────────┘
```

### 2.2 User Flows

**Flow 1: First-time indexing**
1. `docindex index ~/notes/raptor-paper.md`
2. `parser.rs`: Parse Markdown headings with `pulldown-cmark` into tree nodes.
3. `chunker.rs`: Compute `H_structural` and split at entropy peaks.
4. `embed`: Vectorize each chunk with `nomic-embed-text-v1.5`.
5. `store.rs`: Save document/nodes to SQLite and append vectors to `vectors.bin`.
6. stdout: `{"doc_id": 1, "chunks": 12, "elapsed_ms": 340}`

**Flow 2: Search**
1. `docindex search "attention mechanism" --top 5 --json`
2. `embed`: Vectorize query.
3. `search.rs`: Load vectors from `vectors.bin` and compute cosine similarity across all nodes.
4. Return top-5 nodes with score, content, title, and document path.

**Flow 3: Inspect document tree**
1. `docindex tree 1`
2. `store.rs`: Query nodes for `doc_id = 1`.
3. Print hierarchical tree as JSON.

**Flow 4: Batch ingestion from external scripts**
1. External script spawns `docindex index <path>` (or `docindex bulk <dirs...>`).
2. Parses JSON stdout for success/failure reporting.

---

## 3. Initial State

### 3.1 Starting Point
Greenfield Rust crate — no pre-existing code.

### 3.2 External Integration Points

| Consumer | Integration Method |
|----------|--------------------|
| MCP clients (Claude Code, Cursor, etc.) | `docindex serve --mcp` (stdio transport) |
| HTTP clients / local daemons | `docindex serve --http --port 8400` |
| Batch ingestors / scripts | CLI subprocess (`docindex sync`, `docindex bulk`, `docindex search --json`) |

---

## 4. Target Layout

### 4.1 Project Structure

```
docindex/
├── Cargo.toml
├── src/
│   ├── lib.rs              # Public library API
│   ├── cli.rs              # clap subcommands
│   ├── main.rs             # Binary entry point
│   ├── ingest/
│   │   ├── mod.rs          # IngestPipeline
│   │   ├── parser.rs       # MarkdownParser, PdfParser
│   │   └── chunker.rs      # Chunker (S2-Entropy)
│   ├── index/
│   │   ├── mod.rs          # Index exports
│   │   ├── tree.rs         # ClusterTree (v0.2: PCA + GMM)
│   │   └── search.rs       # CollapsedSearch + tree_traversal_search
│   ├── embed/
│   │   ├── mod.rs
│   │   └── provider.rs     # EmbedProvider trait + OrtProvider + MlxProvider
│   └── store.rs            # Store (SQLite + mmap)
├── tests/
│   ├── unit/
│   │   ├── test_parser.rs
│   │   ├── test_chunker.rs
│   │   ├── test_search.rs
│   │   ├── test_embed.rs
│   │   └── test_store.rs
│   └── integration/
│       ├── test_index_md.rs
│       ├── test_index_pdf.rs
│       └── test_search_e2e.rs
├── fixtures/
│   ├── sample.md           # Sample Markdown fixture
│   └── sample.pdf          # Sample PDF fixture
└── docs/
    ├── adr/
    └── specs/
```

### 4.2 Dependency Flow

```
cli.rs → api.rs / lib.rs
              ├→ ingest/ (parser → chunker)
              ├→ embed/ (EmbedProvider)
              ├→ index/ (tree → search)
              └→ store.rs (SQLite + mmap)

Unidirectional: cli → api/lib → {ingest, embed, index} → store
No direct cross-dependencies among ingest, embed, and index.
```

---

## 5. Module Details

### 5.1 `ingest/parser.rs`

**Input**: File path (Markdown or PDF)
**Output**: `DocumentTree` (node list)

```rust
pub struct DocumentNode {
    pub title: Option<String>,
    pub content: String,
    pub level: u32,           // 0 = root, 1 = h1, 2 = h2, ...
    pub children: Vec<usize>, // Child node indices
    pub start_offset: usize,
    pub end_offset: usize,
}

pub struct DocumentTree {
    pub nodes: Vec<DocumentNode>,
    pub source_type: SourceType, // Markdown | Pdf
}
```

- Markdown: Uses `pulldown-cmark` event iterator to build a tree from `Heading` events.
- PDF: Extracts text via `pdf-extract` and splits paragraphs into child nodes.

### 5.2 `ingest/chunker.rs`

**Input**: `DocumentTree`
**Output**: `Vec<Chunk>` (segmented text + metadata)

v0.1 `H_structural`:
- `w_heading * |heading_level_change|`: Entropy increases on heading level transitions.
- `w_length * |length_deviation|`: Entropy increases when segment length deviates from the mean.
- Peak detection: Local maxima above `mean + 0.5 * std` mark chunk boundaries.

### 5.3 `index/search.rs` (v0.1)

**Input**: Query vector + stored node vectors
**Output**: `Vec<SearchResult>`

Collapsed tree search:
1. Memory-map `vectors.bin` and decode vectors.
2. Compute cosine similarity between query vector and all node vectors.
3. Sort and truncate to top-K.
4. Enrich results with document path, title, and content.

### 5.4 `embed/provider.rs`

```rust
pub trait EmbedProvider: Send + Sync {
    fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;
    fn dim(&self) -> usize;
}

pub struct OrtProvider {
    session: ort::session::Session,
    tokenizer: tokenizers::Tokenizer,
}
```

### 5.5 `store.rs`

```rust
impl Store {
    pub fn open(db_dir: &Path) -> Result<Self>;
    pub fn save_document(&self, doc: &DocumentMeta) -> Result<i64>;
    pub fn save_nodes(&self, doc_id: i64, nodes: &[NodeRecord]) -> Result<()>;
    pub fn append_vectors(&mut self, vectors: &[Vec<f32>]) -> Result<usize>;
    pub fn load_all_vectors(&self) -> Result<Vec<f32>>;
    pub fn get_tree(&self, doc_id: i64) -> Result<Vec<NodeRecord>>;
    pub fn search_fts(&self, query: &str, limit: usize) -> Result<Vec<(i64, f32)>>;
}
```

---

## 6. CLI Specification (v0.1 Design)

### 6.1 `docindex index`

```
docindex index <path> [--db <path>] [--model <path>]

Input: Markdown or PDF file path
Output (JSON):
{
  "doc_id": 1,
  "title": "RAPTOR: Recursive Abstractive Processing...",
  "source_type": "markdown",
  "chunks": 12,
  "nodes": 12,
  "elapsed_ms": 340
}
```

### 6.2 `docindex search`

```
docindex search <query> [--top <N>] [--db <path>] [--json]

Output (JSON with --json):
{
  "query": "attention mechanism",
  "results": [
    {
      "doc_id": 1,
      "node_id": 42,
      "content": "The attention mechanism allows...",
      "path": "/path/to/paper.md",
      "title": "Multi-Head Attention",
      "score": 0.87
    }
  ]
}
```

### 6.3 `docindex tree`

```
docindex tree <doc-id> [--db <path>] [--depth <N>]
```

---

## 7. File Inventory (v0.1)

| File | Description |
|------|-------------|
| `Cargo.toml` | Project manifest |
| `src/main.rs` | Binary entry point |
| `src/lib.rs` | Public library exports |
| `src/cli.rs` | `clap` subcommands |
| `src/ingest/mod.rs` | `IngestPipeline` |
| `src/ingest/parser.rs` | Markdown/PDF parsers |
| `src/ingest/chunker.rs` | S2-Entropy chunker |
| `src/index/mod.rs` | Index module exports |
| `src/index/tree.rs` | `ClusterTree` (v0.2) |
| `src/index/search.rs` | `CollapsedSearch` |
| `src/embed/mod.rs` | Embed module |
| `src/embed/provider.rs` | `EmbedProvider` trait + `OrtProvider` |
| `src/store.rs` | SQLite + mmap store |
| `tests/unit/*` | Unit tests |
| `tests/integration/*` | Integration tests |
| `fixtures/sample.md` | Sample Markdown fixture |
| `fixtures/sample.pdf` | Sample PDF fixture |

---

## 8. Proof-of-Concept Checks

### POC-1: `ort` + `nomic-embed` ONNX Loading
**Target**: Load `nomic-embed-text-v1.5` via `ort` and verify embedding generation.

| # | Check |
|---|-------|
| 1 | Register execution provider cleanly in `ort` 2.0 RC |
| 2 | Load `nomic-embed` ONNX model (<3 s) |
| 3 | Embed 32-text batch |
| 4 | Memory usage <600 MB |

**Command**: `cargo run --example poc_embed`
**Fallback**: `fastembed-rs`

### POC-2: `pdf-extract` Text Extraction Quality
**Target**: Text extraction accuracy on academic paper PDFs (multi-column order, tables/equations, UTF-8 text).
**Fallback**: `pdftotext` (poppler CLI) or `pdf_oxide`.

### POC-3: GMM Clustering (Pre-v0.2)
**Target**: PCA 768 → 20 dim reduction, GMM convergence, BIC-based cluster selection, soft assignment.

---

## Definition of Done (v0.1)

### Executable Checks
- [x] #1 `cargo build --release` succeeds
- [x] #2 `cargo test` passes with 0 failures
- [x] #3 Markdown indexing creates heading-based tree nodes and stores embeddings (`test_index_md`)
- [x] #4 Embedding generation returns 768-dim vectors (`test_embed`)
- [x] #5 PDF text extraction and indexing (`test_index_pdf`)
- [x] #6 S2-Entropy `H_structural` chunking splits at entropy peaks (`test_chunker`)
- [x] #7 Collapsed tree search returns relevant top-5 sections (`test_search_e2e`)
- [x] #8 CLI `index` + `search --json` produce valid JSON
- [x] #9 SQLite + mmap store integrity (`test_store`)
- [x] #10 Document tree inspection (`test_search`)

### Performance & Scope Goals
- Index a single paper in <5 s on a 16 GB Apple Silicon laptop
- Search latency <50 ms across 100 documents
- Peak RSS <600 MB including embedding model
- Clean standard Cargo build (`cargo clean && cargo build`)

---

## Scope Summary

### Included in v0.1
- Markdown heading parser (`pulldown-cmark`)
- PDF text extraction (`pdf-extract`)
- S2-Entropy `H_structural` chunking
- `ort` + `nomic-embed-text-v1.5` embeddings
- Collapsed-tree cosine similarity search
- SQLite + mmap storage
- CLI: `index`, `search`, `tree`, `info`

### Deferred to Later Versions
- GMM clustering / PCA reduction (v0.2)
- LLM summary tree (v0.2)
- `sync` / `watch` / `export` commands (v0.3)
- MCP & HTTP servers (v1.0)
- Path Relevance EMA tree traversal (v1.0)
