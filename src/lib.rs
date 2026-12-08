pub mod api;
pub mod cli;
pub mod embed;
pub mod hardening;
pub mod http;
pub mod index;
pub mod ingest;
pub mod mcp;
pub mod quant;
pub mod schema;
pub mod store;

pub use cli::process_watch_event;
pub use embed::provider::{EmbedProvider, MlxProvider, OrtProvider, SummarizeProvider};
pub use index::search::{tree_traversal_search, SearchResult};
pub use index::{CollapsedSearch, SearchStrategy};
pub use ingest::{
    Chunk, Chunker, DocumentNode, DocumentTree, IngestPipeline, MarkdownParser, Segment, SourceType,
};
pub use store::{DocumentMeta, NodeRecord, Store};
