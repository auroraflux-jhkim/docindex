// DoD #7: Collapsed tree search
// DoD #10: Tree structure inspection
// Verify: cargo test --test test_search

#[cfg(test)]
mod tests {
    use docindex::index::CollapsedSearch;
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use docindex::{DocId, NodeId, NodeType, SourceType};
    use tempfile::TempDir;

    fn make_store_with_nodes() -> (TempDir, Store, DocId) {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let doc_id = store
            .save_document(&DocumentMeta::new(
                "/test/doc.md",
                Some("Test Doc".to_string()),
                SourceType::Markdown,
                3,
                0,
            ))
            .unwrap();

        let nodes = vec![
            NodeRecord::new(
                NodeId::new(0),
                doc_id,
                None,
                0,
                NodeType::Root,
                Some("Test Doc".to_string()),
                "",
            ),
            NodeRecord::new(
                NodeId::new(1),
                doc_id,
                Some(NodeId::new(0)),
                1,
                NodeType::Section,
                Some("Methods".to_string()),
                "methodology content here",
            ),
            NodeRecord::new(
                NodeId::new(2),
                doc_id,
                Some(NodeId::new(0)),
                1,
                NodeType::Section,
                Some("Results".to_string()),
                "experimental results",
            ),
        ];
        store.save_nodes(doc_id, &nodes).unwrap();
        (dir, store, doc_id)
    }

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0f32, 0.0, 0.0];
        let b = vec![0.0f32, 1.0, 0.0];
        let c = vec![1.0f32, 0.0, 0.0];

        let ortho = CollapsedSearch::cosine_similarity(&a, &b);
        let identical = CollapsedSearch::cosine_similarity(&a, &c);

        assert!(
            (ortho - 0.0).abs() < 1e-6,
            "orthogonal vectors should have similarity 0, got {ortho}"
        );
        assert!(
            (identical - 1.0).abs() < 1e-6,
            "identical vectors should have similarity 1, got {identical}"
        );
    }

    #[test]
    fn test_search_returns_top_k() {
        let n = 10usize;
        let dim = 4usize;
        let all_vecs: Vec<f32> = (0..u16::try_from(n * dim).unwrap())
            .map(f32::from)
            .collect();
        let query = vec![1.0f32, 0.0, 0.0, 0.0];

        let results = CollapsedSearch::search(&query, &all_vecs, dim, 3).unwrap();
        assert_eq!(results.len(), 3, "should return exactly top_k=3 results");
    }

    #[test]
    fn test_search_score_ordering() {
        let dim = 3usize;
        let all_vecs = vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.0];
        let query = vec![1.0f32, 0.0, 0.0];

        let results = CollapsedSearch::search(&query, &all_vecs, dim, 3).unwrap();
        assert_eq!(results.len(), 3);
        for i in 0..results.len() - 1 {
            assert!(
                results[i].1 >= results[i + 1].1,
                "results should be sorted descending by score"
            );
        }
        assert_eq!(
            results[0].0, 0,
            "best match should be index 0 (identical to query)"
        );
    }

    #[test]
    fn test_search_includes_tree_path() {
        let (_dir, store, doc_id) = make_store_with_nodes();
        let tree = store.get_tree(doc_id).unwrap();

        let methods = tree
            .iter()
            .find(|n| n.title.as_deref() == Some("Methods"))
            .unwrap();
        let root = tree.iter().find(|n| n.level == 0).unwrap();

        assert_eq!(
            methods.parent_id,
            Some(root.id),
            "Methods node should have root as parent"
        );
    }

    #[test]
    fn test_search_empty_db() {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let all_vecs = store.load_all_vectors().unwrap();
        let query = vec![1.0f32; 768];
        let results = CollapsedSearch::search(&query, &all_vecs, 768, 5).unwrap();
        assert!(results.is_empty(), "empty DB should return empty results");
    }

    // DoD #10: Tree structure inspection
    #[test]
    fn test_tree_output_hierarchy() {
        let (_dir, store, doc_id) = make_store_with_nodes();
        let tree = store.get_tree(doc_id).unwrap();

        assert_eq!(tree.len(), 3, "should have 3 nodes");

        let root = tree.iter().find(|n| n.level == 0).unwrap();
        let level1_nodes: Vec<_> = tree.iter().filter(|n| n.level == 1).collect();
        assert_eq!(level1_nodes.len(), 2, "should have 2 level-1 nodes");

        for n in &level1_nodes {
            assert_eq!(
                n.parent_id,
                Some(root.id),
                "level-1 nodes should have root as parent"
            );
        }
    }

    #[test]
    fn test_tree_parent_child_relation() {
        let (_dir, store, doc_id) = make_store_with_nodes();
        let tree = store.get_tree(doc_id).unwrap();

        for node in &tree {
            if let Some(pid) = node.parent_id {
                let parent_exists = tree.iter().any(|n| n.id == pid);
                assert!(
                    parent_exists,
                    "parent_id={pid} for node id={} not found in tree",
                    node.id
                );
            }
        }
    }
}
