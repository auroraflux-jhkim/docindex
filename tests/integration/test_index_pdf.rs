#![allow(clippy::cast_possible_wrap)]
// DoD #5: PDF text extraction + indexing — integration tests
// Verify: cargo test --test test_index_pdf
// Expect: extracts text from PDF and creates tree nodes

use std::path::PathBuf;

use docindex::ingest::PdfParser;
use docindex::store::{DocumentMeta, Store};
use docindex::{DEFAULT_VECTOR_DIM, SourceType};
use tempfile::TempDir;

fn sample_pdf_path() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    PathBuf::from(manifest).join("fixtures/sample.pdf")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_index_pdf_end_to_end() {
        let pdf_path = sample_pdf_path();
        let tree = PdfParser::parse(&pdf_path).expect("PdfParser::parse should succeed");

        assert!(!tree.nodes.is_empty(), "tree should have at least one node");

        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let doc = DocumentMeta::new(
            pdf_path.to_string_lossy().into_owned(),
            tree.nodes[0].title.clone(),
            SourceType::Pdf,
            tree.nodes.len() as i64,
            0,
        );
        let doc_id = store
            .save_document(&doc)
            .expect("save_document should succeed");

        let node_records = tree.to_node_records(doc_id, DEFAULT_VECTOR_DIM);
        store
            .save_nodes(doc_id, &node_records)
            .expect("save_nodes should succeed");

        let saved_nodes = store.get_tree(doc_id).unwrap();
        assert!(!saved_nodes.is_empty(), "saved tree should have nodes");
    }

    #[test]
    fn test_index_pdf_text_extraction() {
        let pdf_path = sample_pdf_path();
        let tree = PdfParser::parse(&pdf_path).expect("PdfParser::parse should succeed");

        let has_content = tree.nodes.iter().any(|n| !n.content.is_empty());
        assert!(
            has_content,
            "at least one node should have non-empty content"
        );

        let all_text: String = tree
            .nodes
            .iter()
            .map(|n| n.content.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let lower = all_text.to_lowercase();
        assert!(
            lower.contains("raptor") || lower.contains("retrieval"),
            "extracted text should contain expected keywords, got: {}",
            &all_text[..all_text.len().min(200)]
        );
    }

    #[test]
    fn test_index_pdf_utf8() {
        let pdf_path = sample_pdf_path();
        let tree = PdfParser::parse(&pdf_path).expect("PdfParser::parse should succeed");

        let total_content: String = tree.nodes.iter().map(|n| n.content.clone()).collect();
        assert!(
            !total_content.is_empty(),
            "total extracted text should not be empty"
        );

        for node in &tree.nodes {
            assert!(std::str::from_utf8(node.content.as_bytes()).is_ok());
        }
    }
}
