// RRF hybrid search tests
// Spec: docs/specs/2026-03-12-rrf-hybrid-search-spec.md
// Verify: cargo test --test test_rrf_hybrid

#[cfg(test)]
mod tests {
    use std::path::Path;

    use docindex::api::{fuse_rrf, search_query};
    use docindex::index::SearchStrategy;
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use docindex::{NodeId, NodeType, SourceType};
    use tempfile::TempDir;

    fn make_store_with_fts_nodes() -> (TempDir, Store) {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let doc_id = store
            .save_document(&DocumentMeta::new(
                "/test/rust-guide.md",
                Some("Rust Guide".to_string()),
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
                Some("Rust Guide".to_string()),
                "A comprehensive guide to Rust programming",
            ),
            NodeRecord::new(
                NodeId::new(1),
                doc_id,
                Some(NodeId::new(0)),
                1,
                NodeType::Section,
                Some("Tokio Runtime".to_string()),
                "tokio is an async runtime for Rust applications",
            ),
            NodeRecord::new(
                NodeId::new(2),
                doc_id,
                Some(NodeId::new(0)),
                1,
                NodeType::Section,
                Some("Error Handling".to_string()),
                "error handling patterns in Rust using Result and Option",
            ),
        ];
        store.save_nodes(doc_id, &nodes).unwrap();
        (dir, store)
    }

    // DoD #1: search_fts returns (node_id, bm25_score) tuples with positive scores
    #[test]
    fn test_search_fts_returns_score() {
        let (_dir, store) = make_store_with_fts_nodes();
        let results = store.search_fts("tokio", 10).unwrap();
        assert!(!results.is_empty(), "should find 'tokio'");
        for (node_id, score) in &results {
            assert!(node_id.get() > 0, "node_id should be positive");
            assert!(
                *score > 0.0,
                "bm25 score should be positive (negated), got {score}"
            );
        }
    }

    // DoD #1: BM25 score reflects title weight boost
    #[test]
    fn test_fts_title_weight_boost() {
        let (_dir, store) = make_store_with_fts_nodes();
        let results = store.search_fts("tokio", 10).unwrap();
        assert!(!results.is_empty());
        let top_node_id = results[0].0;
        let node = store.get_node_by_id(top_node_id).unwrap().unwrap();
        assert!(
            node.title.as_deref().unwrap_or("").contains("Tokio"),
            "top result should be the node with 'Tokio' in title, got {:?}",
            node.title
        );
    }

    // DoD #2: RRF fusion — documents ranked high in both signals rank highest overall
    #[test]
    fn test_rrf_fusion_both_signals() {
        let a = NodeId::new(1);
        let b = NodeId::new(2);
        let c = NodeId::new(3);
        let d = NodeId::new(4);

        let fused = fuse_rrf(&[a, b, d], &[a, d, b], 5);
        assert_eq!(fused[0].0, a, "node ranked 1 in both signals should win");

        // Consistent mid-rank across both signals beats top rank in a single signal.
        let fused2 = fuse_rrf(&[c, b, d], &[b, d], 5);
        let score_c = fused2.iter().find(|&&(id, _)| id == c).unwrap().1;
        let score_d = fused2.iter().find(|&&(id, _)| id == d).unwrap().1;
        assert!(
            score_d > score_c,
            "consistent mid-rank in both signals ({score_d}) should beat top in one signal ({score_c})"
        );
    }

    // DoD #2: RRF — results appearing in only one signal are still included
    #[test]
    fn test_rrf_single_signal_included() {
        let (_dir, store) = make_store_with_fts_nodes();
        let fts_results = store.search_fts("tokio", 10).unwrap();
        assert!(!fts_results.is_empty(), "FTS should find 'tokio'");

        let fts_ids: Vec<NodeId> = fts_results.iter().map(|&(id, _)| id).collect();
        let fused = fuse_rrf(&[], &fts_ids, 5);
        assert!(!fused.is_empty(), "FTS-only hits should survive RRF");
        assert!(
            fused[0].1 > 0.0,
            "partial RRF score should be positive: {}",
            fused[0].1
        );
    }

    // DoD #3: Without vectors, FTS5-only search passes through real BM25 scores (not hardcoded 1.0)
    #[test]
    fn test_fts_only_score_not_one() {
        let (dir, _store) = make_store_with_fts_nodes();
        let model_dir = Path::new("/nonexistent/model");
        let results =
            search_query(dir.path(), model_dir, "tokio", 5, SearchStrategy::Collapsed).unwrap();

        assert!(!results.is_empty(), "FTS-only search should return results");
        for r in &results {
            assert!(
                (r.score - 1.0).abs() > f32::EPSILON,
                "FTS-only score should be real BM25 value, not 1.0; got {}",
                r.score
            );
            assert!(
                r.score > 0.0,
                "BM25 score should be positive, got {}",
                r.score
            );
        }
    }

    // DoD #3: FTS5-only results are sorted descending by BM25 score
    #[test]
    fn test_fts_only_ranking() {
        let (dir, _store) = make_store_with_fts_nodes();
        let model_dir = Path::new("/nonexistent/model");
        let results =
            search_query(dir.path(), model_dir, "rust", 10, SearchStrategy::Collapsed).unwrap();

        assert!(
            !results.is_empty(),
            "FTS-only search for 'rust' should return results"
        );
        for i in 0..results.len().saturating_sub(1) {
            assert!(
                results[i].score >= results[i + 1].score,
                "FTS-only results should be sorted descending by BM25 score: [{i}]={} >= [{}]={}",
                results[i].score,
                i + 1,
                results[i + 1].score
            );
        }
    }

    // DoD #5: Store layer — malformed FTS query syntax returns empty results
    #[test]
    fn test_fts_syntax_error_fallback() {
        let (_dir, store) = make_store_with_fts_nodes();
        let results = store.search_fts("\"unclosed quote", 10).unwrap();
        assert!(
            results.is_empty(),
            "malformed FTS query should return empty, not error"
        );
    }

    // DoD #5: search_query layer — malformed FTS query returns Ok without panicking
    #[test]
    fn test_fts_syntax_error_search_query_fallback() {
        let (dir, _) = make_store_with_fts_nodes();
        let model_dir = Path::new("/nonexistent/model");
        let results = search_query(
            dir.path(),
            model_dir,
            "\"unclosed quote",
            5,
            SearchStrategy::Collapsed,
        );
        assert!(
            results.is_ok(),
            "search_query should not error on malformed FTS query"
        );
    }

    // DoD #2: Verify title-boosted ranking via search_query on the FTS-only path
    #[test]
    fn test_fts_only_rrf_ranking_via_search_query() {
        let (dir, _) = make_store_with_fts_nodes();
        let model_dir = Path::new("/nonexistent/model");
        let results = search_query(
            dir.path(),
            model_dir,
            "tokio",
            10,
            SearchStrategy::Collapsed,
        )
        .unwrap();
        assert!(!results.is_empty());
        assert!(
            results[0].title.as_deref().unwrap_or("").contains("Tokio"),
            "FTS-only search_query should rank title match first, got {:?}",
            results[0].title
        );
    }
}
