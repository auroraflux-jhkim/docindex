// DoD #5: PDF text extraction + indexing — integration tests
// Verify: cargo test --test test_index_pdf
// Expect: extracts text from PDF and creates tree nodes

use docindex::ingest::PdfParser;
use docindex::store::{DocumentMeta, NodeRecord, Store};
use std::path::PathBuf;
use tempfile::TempDir;

fn sample_pdf_path() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    PathBuf::from(manifest).join("fixtures/sample.pdf")
}

fn tree_to_node_records(tree: &docindex::ingest::DocumentTree, doc_id: i64) -> Vec<NodeRecord> {
    tree.nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let parent_id: Option<i64> = tree
                .nodes
                .iter()
                .enumerate()
                .find(|(_, candidate)| candidate.children.contains(&i))
                .map(|(parent_idx, _)| parent_idx as i64);

            NodeRecord {
                id: i as i64,
                doc_id,
                parent_id,
                level: node.level as i64,
                node_type: if node.level == 0 {
                    "root".to_string()
                } else {
                    "section".to_string()
                },
                title: node.title.clone(),
                content: node.content.clone(),
                start_offset: node.start_offset as i64,
                end_offset: node.end_offset as i64,
                vector_offset: None,
                vector_dim: 768,
            }
        })
        .collect()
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

        let doc = DocumentMeta {
            path: pdf_path.to_string_lossy().to_string(),
            title: tree.nodes[0].title.clone(),
            source_type: "pdf".to_string(),
            chunk_count: tree.nodes.len() as i64,
            file_mtime: 0,
        };
        let doc_id = store
            .save_document(&doc)
            .expect("save_document should succeed");

        let node_records = tree_to_node_records(&tree, doc_id);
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

        // Rust String is always valid UTF-8; additionally verify content is non-empty
        let total_content: String = tree.nodes.iter().map(|n| n.content.clone()).collect();
        assert!(
            !total_content.is_empty(),
            "total extracted text should not be empty"
        );

        // Verify all content nodes are valid strings (guaranteed by type, but explicit)
        for node in &tree.nodes {
            assert!(std::str::from_utf8(node.content.as_bytes()).is_ok());
        }
    }
}
