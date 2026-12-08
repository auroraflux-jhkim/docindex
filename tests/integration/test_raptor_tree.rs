#![allow(clippy::cast_precision_loss, clippy::cast_possible_wrap)]
// DoD #4, #5, #7: RAPTOR integration tests — MlxProvider, ClusterTree, search
// Verify: cargo test --test test_raptor_tree
#[cfg(test)]
mod tests {
    use docindex::embed::provider::{EmbedProvider, SummarizeProvider};
    use docindex::index::ClusterTree;
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use docindex::{DocId, NodeId, NodeType, Result, SourceType};
    use tempfile::TempDir;

    struct MockSummarizer;

    impl SummarizeProvider for MockSummarizer {
        fn summarize(&self, texts: &[&str]) -> Result<String> {
            let combined = texts.join(" ");
            Ok(combined.chars().take(100).collect())
        }
    }

    struct MockEmbedder;

    impl EmbedProvider for MockEmbedder {
        fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let seed = t.len() as f32 + i as f32;
                    (0..768)
                        .map(|d| ((seed + d as f32) * 0.001).sin())
                        .collect()
                })
                .collect())
        }

        fn dim(&self) -> usize {
            768
        }
    }

    fn make_leaf_records(n: usize, doc_id: DocId) -> Vec<NodeRecord> {
        (0..n)
            .map(|i| {
                let mut rec = NodeRecord::new(
                    NodeId::new((i + 1) as i64),
                    doc_id,
                    None,
                    1,
                    NodeType::Leaf,
                    Some(format!("Leaf {i}")),
                    format!("leaf content chunk number {i} with unique keyword leaf{i}"),
                );
                rec.start_offset = (i * 10) as i64;
                rec.end_offset = (i * 10 + 10) as i64;
                rec
            })
            .collect()
    }

    // DoD #4: MlxProvider summarization via mlx_lm.server
    #[test]
    #[ignore = "requires a running mlx_lm.server instance"]
    fn test_mlx_summarize_returns_text() {
        use docindex::embed::provider::MlxProvider;
        let url = std::env::var("MLX_URL").unwrap_or_else(|_| "http://localhost:11481".to_string());
        let provider = MlxProvider::new(url);
        let result = provider.summarize(&["Hello world"]).unwrap();
        assert!(!result.is_empty(), "summarize should return non-empty text");
    }

    #[test]
    #[ignore = "requires a running mlx_lm.server instance"]
    fn test_mlx_summarize_preserves_keywords() {
        use docindex::embed::provider::MlxProvider;
        let url = std::env::var("MLX_URL").unwrap_or_else(|_| "http://localhost:11481".to_string());
        let provider = MlxProvider::new(url);
        let text = "The mitochondria is the powerhouse of the cell";
        let result = provider.summarize(&[text]).unwrap();
        assert!(
            result.to_lowercase().contains("mitochondria")
                || result.to_lowercase().contains("powerhouse"),
            "summary should preserve key concepts"
        );
    }

    // DoD #5: ClusterTree::build constructs recursive RAPTOR tree
    #[test]
    fn test_cluster_tree_builds_summary_nodes() {
        let dir = TempDir::new().unwrap();
        let mut store = Store::open(dir.path()).unwrap();

        let doc_id = store
            .save_document(&DocumentMeta::new(
                "test.md",
                Some("Test".to_string()),
                SourceType::Markdown,
                20,
                0,
            ))
            .unwrap();

        let leaves = make_leaf_records(20, doc_id);
        store.save_nodes(doc_id, &leaves).unwrap();

        let mut embedder = MockEmbedder;
        let summarizer = MockSummarizer;

        let result =
            ClusterTree::build(&leaves, &mut embedder, &summarizer, &mut store, doc_id).unwrap();

        assert!(!result.is_empty(), "20 leaves should produce summary nodes");

        let tree = store.get_tree(doc_id).unwrap();
        let summary_count = tree
            .iter()
            .filter(|n| n.node_type == NodeType::Summary)
            .count();
        assert!(summary_count > 0, "summary nodes should be stored in store");
    }

    #[test]
    fn test_cluster_tree_terminates() {
        let dir = TempDir::new().unwrap();
        let mut store = Store::open(dir.path()).unwrap();

        let doc_id = store
            .save_document(&DocumentMeta::new(
                "test2.md",
                Some("Test2".to_string()),
                SourceType::Markdown,
                8,
                0,
            ))
            .unwrap();

        let leaves = make_leaf_records(8, doc_id);
        store.save_nodes(doc_id, &leaves).unwrap();

        let mut embedder = MockEmbedder;
        let summarizer = MockSummarizer;

        let result =
            ClusterTree::build(&leaves, &mut embedder, &summarizer, &mut store, doc_id).unwrap();

        assert!(
            result.is_empty(),
            "8 leaves (≤11) should produce no summary nodes"
        );
    }

    // DoD #7: Search includes summary nodes
    #[test]
    fn test_search_includes_summary() {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let doc_id = store
            .save_document(&DocumentMeta::new(
                "test3.md",
                Some("Test3".to_string()),
                SourceType::Markdown,
                1,
                0,
            ))
            .unwrap();

        let leaf = NodeRecord::new(
            NodeId::new(1),
            doc_id,
            None,
            1,
            NodeType::Leaf,
            Some("Leaf".to_string()),
            "ordinary leaf text",
        );
        store.save_nodes(doc_id, &[leaf]).unwrap();

        let summary = NodeRecord::new(
            NodeId::new(0),
            doc_id,
            None,
            2,
            NodeType::Summary,
            Some("Summary".to_string()),
            "uniquekeyword123 summary node content",
        );
        store.save_summary_nodes(doc_id, &[summary]).unwrap();

        let fts_results = store.search_fts("uniquekeyword123", 20).unwrap();
        assert!(
            !fts_results.is_empty(),
            "FTS search should find summary node"
        );

        let ids: Vec<NodeId> = fts_results.iter().map(|&(id, _)| id).collect();
        let tree = store.get_tree(doc_id).unwrap();
        let matched_nodes: Vec<_> = tree.iter().filter(|n| ids.contains(&n.id)).collect();
        let found_summary = matched_nodes
            .iter()
            .any(|n| n.node_type == NodeType::Summary);
        assert!(found_summary, "FTS result should include summary node");
    }
}
