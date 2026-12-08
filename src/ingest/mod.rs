pub mod chunker;
pub mod parser;

pub use chunker::{Chunk, Chunker, Segment};
pub use parser::{DocumentNode, DocumentTree, MarkdownParser, PdfParser, SourceType};

use anyhow::Result;
use std::path::Path;

pub struct IngestPipeline;

impl IngestPipeline {
    pub fn ingest_file(path: &Path) -> Result<DocumentTree> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        match ext.as_str() {
            "md" | "markdown" => {
                let content = std::fs::read_to_string(path)?;
                MarkdownParser::parse(&content)
            }
            "pdf" => PdfParser::parse(path),
            other => anyhow::bail!("Unsupported file type: {other}"),
        }
    }
}
