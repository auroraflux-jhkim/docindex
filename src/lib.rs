//! `docindex` — lightweight local document indexer with hierarchical tree retrieval,
//! hybrid vector + SQLite FTS5 BM25 search, RAPTOR-style PCA/GMM clustering, and
//! MCP/HTTP server modes.
//!
//! # Architecture
//!
//! - [`ingest`]: Markdown (`pulldown-cmark`) and PDF (`pdf-extract`) parsers plus S2-Entropy chunking.
//! - [`embed`]: Local ONNX Runtime (`ort`) embeddings and optional MLX HTTP summarization traits.
//! - [`index`]: Dual-Gram/primal PCA, diagonal-covariance GMM + BIC sweep, RAPTOR [`ClusterTree`],
//!   [`CollapsedSearch`], and EMA [`tree_traversal_search`].
//! - [`store`]: SQLite (`index.db`, WAL + FTS5) and 8-bit scalar-quantized binary vector storage (`vectors.bin`).
//! - [`api`]: High-level synchronous orchestration shared by [`cli`], [`http`], and [`mcp`].
//! - [`hardening`]: Validated query and path newtypes preventing control chars and path traversal.
//! - [`error`]: Typed library errors ([`Error`]) and stable machine-readable [`ErrorCode`]s.
//!
//! # Quick Example
//!
//! ```
//! use docindex::{Chunker, CollapsedSearch, MarkdownParser, Store};
//!
//! let md = "# Overview\n\nHierarchical search preserves document structure.\n\n## Details\n\nSections stay linked to parents.\n";
//! let tree = MarkdownParser::parse(md).unwrap();
//! let chunks = Chunker::new(20).chunk(&tree);
//! assert!(!chunks.is_empty());
//!
//! let vectors = vec![1.0_f32, 0.0, 0.0, 1.0];
//! let hits = CollapsedSearch::search(&[1.0, 0.0], &vectors, 2, 1).unwrap();
//! assert_eq!(hits[0].0, 0);
//! ```

#![warn(missing_docs)]

pub mod api;
pub mod cli;
pub mod embed;
pub mod error;
pub mod hardening;
pub mod http;
pub mod index;
pub mod ingest;
pub mod mcp;
pub mod quant;
pub mod schema;
pub mod store;
pub mod types;

pub use cli::process_watch_event;
pub use embed::provider::{EmbedProvider, MlxProvider, OrtProvider, SummarizeProvider};
pub use error::{Error, ErrorCode, Result};
pub use index::search::{SearchResult, tree_traversal_search};
pub use index::{CollapsedSearch, SearchStrategy};
pub use ingest::{
    Chunk, Chunker, DocumentNode, DocumentTree, IngestPipeline, MarkdownParser, Segment, SourceType,
};
pub use store::{DocumentMeta, NodeRecord, RepackResult, Store};
pub use types::{DEFAULT_VECTOR_DIM, DocId, NodeId, NodeType, WatchAction};
