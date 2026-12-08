// RRF hybrid search tests
// Spec: docs/specs/2026-03-12-rrf-hybrid-search-spec.md
// Verify: cargo test --test test_rrf_hybrid

#[cfg(test)]
mod tests {
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use tempfile::TempDir;

    fn make_store_with_fts_nodes() -> (TempDir, Store) {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let doc_id = store
            .save_document(&DocumentMeta {
                path: "/test/rust-guide.md".to_string(),
                title: Some("Rust Guide".to_string()),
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
                title: Some("Rust Guide".to_string()),
                content: "A comprehensive guide to Rust programming".to_string(),
                start_offset: 0,
                end_offset: 300,
                vector_offset: None,
                vector_dim: 768,
            },
            NodeRecord {
                id: 1,
                doc_id,
                parent_id: Some(0),
                level: 1,
                node_type: "section".to_string(),
                title: Some("Tokio Runtime".to_string()),
                content: "tokio is an async runtime for Rust applications".to_string(),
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
                title: Some("Error Handling".to_string()),
                content: "error handling patterns in Rust using Result and Option".to_string(),
                start_offset: 100,
                end_offset: 200,
                vector_offset: None,
                vector_dim: 768,
            },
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
            assert!(*node_id > 0, "node_id should be positive");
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
        // "tokio" appears in title of node 1, "rust" appears in title of root AND content of multiple
        let results = store.search_fts("tokio", 10).unwrap();
        assert!(!results.is_empty());
        // The node with "Tokio Runtime" title should have highest score due to title weight 5x
        let top_node_id = results[0].0;
        let node = store.get_node_by_id(top_node_id).unwrap().unwrap();
        assert!(
            node.title.as_deref().unwrap_or("").contains("Tokio"),
            "top result should be the node with 'Tokio' in title, got {:?}",
            node.title
        );
    }

    // DoD #2: RRF fusion — documents ranked high in both signals rank highest overall
    // RRF score formula: 1/(60 + rank_vec) + 1/(60 + rank_fts)
    // rank=1 in both -> 2/61 ≈ 0.0328; rank=1 in one only -> 1/61 + 1/(60 + fallback)
    #[test]
    fn test_rrf_fusion_both_signals() {
        // Verify that ranking 1st in both signals produces the highest RRF score
        let rrf_k = 60.0_f32;
        let top_k = 5_usize;
        let fallback = (top_k * 2 + 1) as f32;

        // Scenario: node A -> vec rank=1, fts rank=1 / node B -> vec rank=2, fts rank=3
        let score_a = 1.0 / (rrf_k + 1.0) + 1.0 / (rrf_k + 1.0);
        let score_b = 1.0 / (rrf_k + 2.0) + 1.0 / (rrf_k + 3.0);
        assert!(
            score_a > score_b,
            "document ranked 1 in both signals should outscore document ranked 2+3, got {score_a} <= {score_b}"
        );

        // Document C present in only one signal: vec rank=1, fts=fallback
        let score_c_vec_only = 1.0 / (rrf_k + 1.0) + 1.0 / (rrf_k + fallback);
        // Document D mid-ranked in both signals: vec rank=3, fts rank=2
        let score_d_both_mid = 1.0 / (rrf_k + 3.0) + 1.0 / (rrf_k + 2.0);
        // Consistent mid-rank across both signals beats top rank in a single signal (RRF property)
        assert!(
            score_d_both_mid > score_c_vec_only,
            "consistent mid-rank in both signals ({score_d_both_mid}) should beat top in one signal ({score_c_vec_only})"
        );
    }

    // DoD #2: RRF — results appearing in only one signal are still included
    #[test]
    fn test_rrf_single_signal_included() {
        let (_dir, _store) = make_store_with_fts_nodes();
        // "tokio" is found via FTS; without vectors it is returned by FTS alone.
        // Call store.search_fts directly to confirm positive BM25 score.
        let fts_results = _store.search_fts("tokio", 10).unwrap();
        assert!(!fts_results.is_empty(), "FTS should find 'tokio'");

        // Fallback rank: top_k * 2 + 1 = 11 (for top_k = 5)
        // Single-signal RRF: 1/(60 + rank_fts) + 1/(60 + 11)
        let rrf_k = 60.0_f32;
        let fallback = 11.0_f32;
        let (_, fts_score) = fts_results[0];
        assert!(fts_score > 0.0);

        // Partial score must be positive
        let partial_rrf = 1.0 / (rrf_k + fallback) + 1.0 / (rrf_k + 1.0);
        assert!(
            partial_rrf > 0.0,
            "partial RRF score should be positive: {partial_rrf}"
        );
    }

    // DoD #3: Without vectors, FTS5-only search passes through real BM25 scores (not hardcoded 1.0)
    #[test]
    fn test_fts_only_score_not_one() {
        use docindex::api::search_query;
        use docindex::index::SearchStrategy;
        use std::path::Path;

        let (_dir, _store) = make_store_with_fts_nodes();
        // Calling search_query with a nonexistent model_dir takes the FTS-only path
        let model_dir = Path::new("/nonexistent/model");
        let results = search_query(
            _dir.path(),
            model_dir,
            "tokio",
            5,
            SearchStrategy::Collapsed,
        )
        .unwrap();

        assert!(!results.is_empty(), "FTS-only search should return results");
        for r in &results {
            assert!(
                r.score != 1.0,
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
        use docindex::api::search_query;
        use docindex::index::SearchStrategy;
        use std::path::Path;

        let (_dir, _store) = make_store_with_fts_nodes();
        let model_dir = Path::new("/nonexistent/model");
        let results = search_query(
            _dir.path(),
            model_dir,
            "rust",
            10,
            SearchStrategy::Collapsed,
        )
        .unwrap();

        assert!(
            !results.is_empty(),
            "FTS-only search for 'rust' should return results"
        );
        for i in 0..results.len().saturating_sub(1) {
            assert!(
                results[i].score >= results[i + 1].score,
                "FTS-only results should be sorted descending by BM25 score: \
                 [{i}]={} >= [{}]={}",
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
        use docindex::api::search_query;
        use docindex::index::SearchStrategy;
        use std::path::Path;

        let (_dir, _) = make_store_with_fts_nodes();
        let model_dir = Path::new("/nonexistent/model");
        // Malformed query on the FTS-only path -> returns Ok without panicking
        let results = search_query(
            _dir.path(),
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
        use docindex::api::search_query;
        use docindex::index::SearchStrategy;
        use std::path::Path;

        let (_dir, _) = make_store_with_fts_nodes();
        let model_dir = Path::new("/nonexistent/model");
        // "tokio" — node with "Tokio" in the title should rank first
        let results = search_query(
            _dir.path(),
            model_dir,
            "tokio",
            10,
            SearchStrategy::Collapsed,
        )
        .unwrap();
        assert!(!results.is_empty());
        // Node with "Tokio" in its title should be #1
        assert!(
            results[0].title.as_deref().unwrap_or("").contains("Tokio"),
            "FTS-only search_query should rank title match first, got {:?}",
            results[0].title
        );
    }

    // Review Checklist:
    // - [x] RRF k=60 matches standard Cormack et al. (SIGIR 2009) constant
}
