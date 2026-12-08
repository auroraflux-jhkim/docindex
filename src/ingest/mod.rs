//! Document ingestion pipeline: Markdown/PDF parsing and S2-Entropy chunking.

pub mod chunker;
pub mod parser;

pub use chunker::{Chunk, Chunker, Segment};
pub use parser::{DocumentNode, DocumentTree, MarkdownParser, PdfParser, SourceType};

use std::path::Path;

use crate::error::{Error, Result};

/// Entry point for ingesting supported document files from disk.
pub struct IngestPipeline;

impl IngestPipeline {
    /// Parses a `.md`, `.markdown`, or `.pdf` file at `path` into a [`DocumentTree`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedFileType`] for unsupported extensions, [`Error::Io`] if
    /// reading a Markdown file fails, or [`Error::Parse`] if PDF extraction fails.
    pub fn ingest_file(path: &Path) -> Result<DocumentTree> {
        let Some(source_type) = SourceType::from_path(path) else {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            return Err(Error::UnsupportedFileType(ext));
        };

        match source_type {
            SourceType::Markdown => {
                let content = std::fs::read_to_string(path)?;
                MarkdownParser::parse(&content)
            }
            SourceType::Pdf => PdfParser::parse(path),
        }
    }
}
