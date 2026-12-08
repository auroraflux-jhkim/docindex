// DoD #5: Tree traversal search — hierarchical search using EMA path scores
// Verify: cargo test --test test_tree_traversal

#[cfg(test)]
mod tests {
    use docindex::index::SearchStrategy;
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use docindex::tree_traversal_search;
    use tempfile::TempDir;

    const DIM: usize = 768;

    /// Return a unit vector of length `DIM` with 1.0 at `idx`.
    fn unit_vec(idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; DIM];
        v[idx] = 1.0;
        v
    }

    /// Set up a Store with a 2-level tree:
    /// level 1 (summary): node A, node B  <- max level
    /// level 0 (leaf):    node C (child of A), node D (child of B)
    fn make_tree_store() -> (TempDir, Store, i64) {
        let dir = TempDir::new().unwrap();
        let mut store = Store::open(dir.path()).unwrap();

        let doc_id = store
            .save_document(&DocumentMeta {
                path: "/test/doc.md".to_string(),
                title: Some("Test Doc".to_string()),
                source_type: "markdown".to_string(),
                chunk_count: 4,
                file_mtime: 0,
            })
            .unwrap();

        // unit_vec(0)=[1,0,0,...], unit_vec(1)=[0,1,0,...], etc.
        let vecs: Vec<Vec<f32>> = vec![
            unit_vec(0), // offset 0 — level 1 node A (summary)
            unit_vec(1), // offset 1 — level 1 node B (summary)
            unit_vec(0), // offset 2 — level 0 node C (leaf, child of A)
            unit_vec(2), // offset 3 — level 0 node D (leaf, child of B)
        ];
        let base_offset = store.append_vectors(&vecs).unwrap();

        // local id: 0=A(level1), 1=B(level1), 2=C(level0,parent=A), 3=D(level0,parent=B)
        let nodes = vec![
            NodeRecord {
                id: 0,
                doc_id,
                parent_id: None,
                level: 1,
                node_type: "summary".to_string(),
                title: Some("Summary A".to_string()),
                content: "summary a content".to_string(),
                start_offset: 0,
                end_offset: 50,
                vector_offset: Some(base_offset as i64),
                vector_dim: DIM as i64,
            },
            NodeRecord {
                id: 1,
                doc_id,
                parent_id: None,
                level: 1,
                node_type: "summary".to_string(),
                title: Some("Summary B".to_string()),
                content: "summary b content".to_string(),
                start_offset: 50,
                end_offset: 100,
                vector_offset: Some((base_offset + 1) as i64),
                vector_dim: DIM as i64,
            },
            NodeRecord {
                id: 2,
                doc_id,
                parent_id: Some(0), // child of A (by local id)
                level: 0,
                node_type: "leaf".to_string(),
                title: Some("Leaf C".to_string()),
                content: "leaf c content".to_string(),
                start_offset: 0,
                end_offset: 25,
                vector_offset: Some((base_offset + 2) as i64),
                vector_dim: DIM as i64,
            },
            NodeRecord {
                id: 3,
                doc_id,
                parent_id: Some(1), // child of B (by local id)
                level: 0,
                node_type: "leaf".to_string(),
                title: Some("Leaf D".to_string()),
                content: "leaf d content".to_string(),
                start_offset: 50,
                end_offset: 75,
                vector_offset: Some((base_offset + 3) as i64),
                vector_dim: DIM as i64,
            },
        ];

        store.save_nodes(doc_id, &nodes).unwrap();
        (dir, store, doc_id)
    }

    #[test]
    fn test_tree_traversal_returns_results() {
        let (_dir, store, doc_id) = make_tree_store();

        // query: unit_vec(0) -> cosine similarity 1.0 with node A (summary) and node C (leaf)
        let query = unit_vec(0);
        let results = tree_traversal_search(&query, &store, doc_id, 2, 0.5).unwrap();

        assert!(
            !results.is_empty(),
            "tree traversal should return results for matching query"
        );
        assert!(results.len() <= 2, "should respect top_k=2 limit");
        // All results must belong to the queried doc_id
        for r in &results {
            assert_eq!(r.doc_id, doc_id);
        }
    }

    #[test]
    fn test_tree_traversal_path_score_ema() {
        let (_dir, store, doc_id) = make_tree_store();
        // query: unit_vec(0)
        // node A (level=1, no parent): cosine(q, unit_vec(0)) = 1.0 → path_score = 1.0
        // node C (level=0, parent=A): cosine(q, unit_vec(0)) = 1.0
        //   path_score = 0.5 * 1.0 + 0.5 * 1.0 = 1.0
        // node B (level=1, no parent): cosine(q, unit_vec(1)) = 0.0 → path_score = 0.0
        // node D (level=0, parent=B): cosine(q, unit_vec(2)) = 0.0
        //   path_score = 0.5 * 0.0 + 0.5 * 0.0 = 0.0

        let query = unit_vec(0);
        let results = tree_traversal_search(&query, &store, doc_id, 4, 0.5).unwrap();

        // Results should be sorted descending by path_score
        for i in 0..results.len().saturating_sub(1) {
            assert!(
                results[i].score >= results[i + 1].score,
                "results should be sorted by path_score descending: idx={i}"
            );
        }

        // Top result should have a positive path_score
        let top = &results[0];
        assert!(
            top.score > 0.0,
            "top result score should be > 0, got {}",
            top.score
        );

        // EMA blend: expected score for leaf C = 0.5 * 1.0 + 0.5 * 1.0 = 1.0
        assert!(
            (top.score - 1.0).abs() < 1e-5,
            "top leaf score should be 1.0 (both parent and self cosine=1), got {}",
            top.score
        );
    }

    #[test]
    fn test_search_strategy_collapsed_default() {
        let strategy = SearchStrategy::default();
        assert_eq!(
            strategy,
            SearchStrategy::Collapsed,
            "default SearchStrategy should be Collapsed"
        );
    }

    #[test]
    fn test_search_strategy_tree_option() {
        use std::str::FromStr;
        let strategy = SearchStrategy::from_str("tree").unwrap();
        assert_eq!(
            strategy,
            SearchStrategy::Tree,
            "parsing 'tree' should yield SearchStrategy::Tree"
        );

        let strategy2 = SearchStrategy::from_str("collapsed").unwrap();
        assert_eq!(strategy2, SearchStrategy::Collapsed);
    }

    #[test]
    fn test_tree_traversal_respects_levels() {
        let (_dir, store, doc_id) = make_tree_store();

        // Tree: level 1 (summary) -> level 0 (leaf)
        // Tree traversal should return only leaf (level = 0) nodes
        let query = unit_vec(0);
        let results = tree_traversal_search(&query, &store, doc_id, 5, 0.5).unwrap();

        // Returned results should all be level 0 leaves
        let tree = store.get_tree(doc_id).unwrap();
        for result in &results {
            let node = tree.iter().find(|n| n.id == result.node_id).unwrap();
            assert_eq!(
                node.level, 0,
                "tree traversal should return leaf (level=0) nodes, got level={}",
                node.level
            );
        }
    }

    #[test]
    fn test_tree_traversal_empty_db() {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let query = unit_vec(0);
        // doc_id 999 does not exist
        let results = tree_traversal_search(&query, &store, 999, 5, 0.5).unwrap();
        assert!(results.is_empty(), "empty db should return empty results");
    }
}
