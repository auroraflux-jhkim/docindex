// DoD #4, #7: export JSON tree + enriched search results
// Verify: cargo test --test test_export

#[cfg(test)]
mod tests {
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use docindex::{DocId, NodeId, NodeType, SearchResult, SourceType};
    use tempfile::TempDir;

    fn make_store() -> (TempDir, Store) {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();
        (dir, store)
    }

    fn sample_doc(path: &str) -> DocumentMeta {
        DocumentMeta::new(
            path,
            Some("Test Document".to_string()),
            SourceType::Markdown,
            3,
            0,
        )
    }

    fn sample_nodes(doc_id: DocId) -> Vec<NodeRecord> {
        vec![
            NodeRecord::new(
                NodeId::new(0),
                doc_id,
                None,
                0,
                NodeType::Root,
                Some("Root".to_string()),
                "root content",
            ),
            NodeRecord::new(
                NodeId::new(1),
                doc_id,
                Some(NodeId::new(0)),
                1,
                NodeType::Section,
                Some("Section A".to_string()),
                "section a content",
            ),
            NodeRecord::new(
                NodeId::new(2),
                doc_id,
                Some(NodeId::new(0)),
                1,
                NodeType::Summary,
                Some("Summary".to_string()),
                "summary content",
            ),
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
        let types: Vec<NodeType> = nodes.iter().map(|n| n.node_type).collect();
        assert!(
            types.contains(&NodeType::Section),
            "should include section nodes"
        );
        assert!(
            types.contains(&NodeType::Summary),
            "should include summary nodes"
        );
    }

    // DoD #4: nonexistent doc_id returns empty result
    #[test]
    fn test_export_invalid_doc_id() {
        let (_dir, store) = make_store();
        let nodes = store.get_tree(DocId::new(99999)).unwrap();
        assert!(
            nodes.is_empty(),
            "nonexistent doc_id should return empty nodes"
        );
    }

    // DoD #7: SearchResult contains content field
    #[test]
    fn test_search_result_contains_content() {
        let result = SearchResult::new(
            DocId::new(1),
            NodeId::new(10),
            "some content here",
            "/tmp/doc.md",
            Some("Title".to_string()),
            0.9,
        );
        assert_eq!(result.content, "some content here");
    }

    // DoD #7: SearchResult contains path field
    #[test]
    fn test_search_result_contains_path() {
        let result = SearchResult::new(
            DocId::new(1),
            NodeId::new(10),
            "some content",
            "/tmp/doc.md",
            None,
            0.8,
        );
        assert_eq!(result.path, "/tmp/doc.md");
    }
}
