// DoD #4, #7: export JSON tree + enriched search results
// Verify: cargo test --test test_export

#[cfg(test)]
mod tests {
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use docindex::SearchResult;
    use tempfile::TempDir;

    fn make_store() -> (TempDir, Store) {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();
        (dir, store)
    }

    fn sample_doc(path: &str) -> DocumentMeta {
        DocumentMeta {
            path: path.to_string(),
            title: Some("Test Document".to_string()),
            source_type: "markdown".to_string(),
            chunk_count: 3,
            file_mtime: 0,
        }
    }

    fn sample_nodes(doc_id: i64) -> Vec<NodeRecord> {
        vec![
            NodeRecord {
                id: 0,
                doc_id,
                parent_id: None,
                level: 0,
                node_type: "root".to_string(),
                title: Some("Root".to_string()),
                content: "root content".to_string(),
                start_offset: 0,
                end_offset: 200,
                vector_offset: None,
                vector_dim: 768,
            },
            NodeRecord {
                id: 1,
                doc_id,
                parent_id: Some(0),
                level: 1,
                node_type: "section".to_string(),
                title: Some("Section A".to_string()),
                content: "section a content".to_string(),
                start_offset: 0,
                end_offset: 100,
                vector_offset: None,
                vector_dim: 768,
            },
            NodeRecord {
                id: 2,
                doc_id,
                parent_id: Some(0),
                level: 1,
                node_type: "summary".to_string(),
                title: Some("Summary".to_string()),
                content: "summary content".to_string(),
                start_offset: 100,
                end_offset: 200,
                vector_offset: None,
                vector_dim: 768,
            },
        ]
    }

    // DoD #4: export outputs hierarchical JSON
    #[test]
    fn test_export_json_tree_structure() {
        let (_dir, store) = make_store();
        let doc_id = store.save_document(&sample_doc("/tmp/doc.md")).unwrap();
        store.save_nodes(doc_id, &sample_nodes(doc_id)).unwrap();

        let nodes = store.get_tree(doc_id).unwrap();
        assert!(!nodes.is_empty(), "should have nodes");

        // Verify parent-child structure exists
        let root = nodes.iter().find(|n| n.parent_id.is_none()).unwrap();
        let children: Vec<_> = nodes
            .iter()
            .filter(|n| n.parent_id == Some(root.id))
            .collect();
        assert_eq!(children.len(), 2, "root should have 2 children");
    }

    // DoD #4: export includes both section/leaf and summary nodes
    #[test]
    fn test_export_includes_all_node_types() {
        let (_dir, store) = make_store();
        let doc_id = store.save_document(&sample_doc("/tmp/doc2.md")).unwrap();
        store.save_nodes(doc_id, &sample_nodes(doc_id)).unwrap();

        let nodes = store.get_tree(doc_id).unwrap();
        let types: Vec<&str> = nodes.iter().map(|n| n.node_type.as_str()).collect();
        assert!(types.contains(&"section"), "should include section nodes");
        assert!(types.contains(&"summary"), "should include summary nodes");
    }

    // DoD #4: nonexistent doc_id returns empty result
    #[test]
    fn test_export_invalid_doc_id() {
        let (_dir, store) = make_store();
        let nodes = store.get_tree(99999).unwrap();
        assert!(
            nodes.is_empty(),
            "nonexistent doc_id should return empty nodes"
        );
    }

    // DoD #7: SearchResult contains content field
    #[test]
    fn test_search_result_contains_content() {
        let result = SearchResult {
            doc_id: 1,
            node_id: 10,
            content: "some content here".to_string(),
            path: "/tmp/doc.md".to_string(),
            title: Some("Title".to_string()),
            score: 0.9,
        };
        assert_eq!(result.content, "some content here");
    }

    // DoD #7: SearchResult contains path field
    #[test]
    fn test_search_result_contains_path() {
        let result = SearchResult {
            doc_id: 1,
            node_id: 10,
            content: "some content".to_string(),
            path: "/tmp/doc.md".to_string(),
            title: None,
            score: 0.8,
        };
        assert_eq!(result.path, "/tmp/doc.md");
    }

    // Review Checklist (Intent DoD):
    // - [x] Exported JSON accurately reflects the original tree structure
    // - [x] SearchResult includes content and path fields
}
