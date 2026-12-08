#![allow(clippy::cast_possible_wrap)]
// DoD #5: Tree traversal search — hierarchical search using EMA path scores
// Verify: cargo test --test test_tree_traversal

#[cfg(test)]
mod tests {
    use docindex::index::SearchStrategy;
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use docindex::{DocId, NodeId, NodeType, SourceType, tree_traversal_search};
    use tempfile::TempDir;

    const DIM: usize = 768;

    fn unit_vec(idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; DIM];
        v[idx] = 1.0;
        v
    }

    fn make_tree_store() -> (TempDir, Store, DocId) {
        let dir = TempDir::new().unwrap();
        let mut store = Store::open(dir.path()).unwrap();

        let doc_id = store
            .save_document(&DocumentMeta::new(
                "/test/doc.md",
                Some("Test Doc".to_string()),
                SourceType::Markdown,
                4,
                0,
            ))
            .unwrap();

        let vecs: Vec<Vec<f32>> = vec![unit_vec(0), unit_vec(1), unit_vec(0), unit_vec(2)];
        let base_offset = store.append_vectors(&vecs).unwrap();

        let mut node_a = NodeRecord::new(
            NodeId::new(0),
            doc_id,
            None,
            1,
            NodeType::Summary,
            Some("Summary A".to_string()),
            "summary a content",
        );
        node_a.vector_offset = Some(base_offset as i64);

        let mut node_b = NodeRecord::new(
            NodeId::new(1),
            doc_id,
            None,
            1,
            NodeType::Summary,
            Some("Summary B".to_string()),
            "summary b content",
        );
        node_b.vector_offset = Some((base_offset + 1) as i64);

        let mut node_c = NodeRecord::new(
            NodeId::new(2),
            doc_id,
            Some(NodeId::new(0)),
            0,
            NodeType::Leaf,
            Some("Leaf C".to_string()),
            "leaf c content",
        );
        node_c.vector_offset = Some((base_offset + 2) as i64);

        let mut node_d = NodeRecord::new(
            NodeId::new(3),
            doc_id,
            Some(NodeId::new(1)),
            0,
            NodeType::Leaf,
            Some("Leaf D".to_string()),
            "leaf d content",
        );
        node_d.vector_offset = Some((base_offset + 3) as i64);

        store
            .save_nodes(doc_id, &[node_a, node_b, node_c, node_d])
            .unwrap();
        (dir, store, doc_id)
    }

    #[test]
    fn test_tree_traversal_returns_results() {
        let (_dir, store, doc_id) = make_tree_store();

        let query = unit_vec(0);
        let results = tree_traversal_search(&query, &store, doc_id, 2, 0.5).unwrap();

        assert!(
            !results.is_empty(),
            "tree traversal should return results for matching query"
        );
        assert!(results.len() <= 2, "should respect top_k=2 limit");
        for r in &results {
            assert_eq!(r.doc_id, doc_id);
        }
    }

    #[test]
    fn test_tree_traversal_path_score_ema() {
        let (_dir, store, doc_id) = make_tree_store();

        let query = unit_vec(0);
        let results = tree_traversal_search(&query, &store, doc_id, 4, 0.5).unwrap();

        for i in 0..results.len().saturating_sub(1) {
            assert!(
                results[i].score >= results[i + 1].score,
                "results should be sorted by path_score descending: idx={i}"
            );
        }

        let top = &results[0];
        assert!(
            top.score > 0.0,
            "top result score should be > 0, got {}",
            top.score
        );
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

        let query = unit_vec(0);
        let results = tree_traversal_search(&query, &store, doc_id, 5, 0.5).unwrap();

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
        let results = tree_traversal_search(&query, &store, DocId::new(999), 5, 0.5).unwrap();
        assert!(results.is_empty(), "empty db should return empty results");
    }
}
