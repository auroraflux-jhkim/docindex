// DoD #7: Collapsed tree search
// DoD #10: Tree structure inspection
// Verify: cargo test --test test_search

#[cfg(test)]
mod tests {
    use docindex::index::CollapsedSearch;
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use tempfile::TempDir;

    fn make_store_with_nodes() -> (TempDir, Store, i64) {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let doc_id = store
            .save_document(&DocumentMeta {
                path: "/test/doc.md".to_string(),
                title: Some("Test Doc".to_string()),
                source_type: "markdown".to_string(),
                chunk_count: 3,
                file_mtime: 0,
            })
            .unwrap();

        let nodes = vec![
            NodeRecord {
                id: 0,
                doc_id,
                parent_id: None,
                level: 0,
                node_type: "root".to_string(),
                title: Some("Test Doc".to_string()),
                content: String::new(),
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
                title: Some("Methods".to_string()),
                content: "methodology content here".to_string(),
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
                node_type: "section".to_string(),
                title: Some("Results".to_string()),
                content: "experimental results".to_string(),
                start_offset: 100,
                end_offset: 200,
                vector_offset: None,
                vector_dim: 768,
            },
        ];
        store.save_nodes(doc_id, &nodes).unwrap();
        (dir, store, doc_id)
    }

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0f32, 0.0, 0.0];
        let b = vec![0.0f32, 1.0, 0.0];
        let c = vec![1.0f32, 0.0, 0.0];

        let sim_ab = CollapsedSearch::cosine_similarity(&a, &b);
        let sim_ac = CollapsedSearch::cosine_similarity(&a, &c);

        assert!(
            (sim_ab - 0.0).abs() < 1e-6,
            "orthogonal vectors should have similarity 0, got {sim_ab}"
        );
        assert!(
            (sim_ac - 1.0).abs() < 1e-6,
            "identical vectors should have similarity 1, got {sim_ac}"
        );
    }

    #[test]
    fn test_search_returns_top_k() {
        let n = 10usize;
        let dim = 4usize;
        let all_vecs: Vec<f32> = (0..n * dim).map(|i| i as f32).collect();
        let query = vec![1.0f32, 0.0, 0.0, 0.0];

        let results = CollapsedSearch::search(&query, &all_vecs, dim, 3).unwrap();
        assert_eq!(results.len(), 3, "should return exactly top_k=3 results");
    }

    #[test]
    fn test_search_score_ordering() {
        let dim = 3usize;
        // vec[0] = [1,0,0] — identical to query (score=1)
        // vec[1] = [0,1,0] — orthogonal (score=0)
        // vec[2] = [0.5,0.5,0] — partial match
        let all_vecs = vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.0];
        let query = vec![1.0f32, 0.0, 0.0];

        let results = CollapsedSearch::search(&query, &all_vecs, dim, 3).unwrap();
        assert_eq!(results.len(), 3);
        // Scores should be non-increasing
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
        // This tests that get_tree returns parent_id info for path reconstruction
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

        // All level-1 nodes should be children of root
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

        // Check that parent_id references are valid node ids within tree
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
