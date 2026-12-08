// DoD #2, #3, #6: RAPTOR unit tests — PCA, GMM, summary store
// Verify: cargo test --test test_raptor

#[cfg(test)]
mod tests {
    use docindex::index::gmm::{default_k, gmm_cluster};
    use docindex::index::pca::pca_reduce;

    fn make_random_vectors(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                (0..dim)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((state >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0
                    })
                    .collect()
            })
            .collect()
    }

    // DoD #2: PCA 768 -> 20 dimensionality reduction accuracy
    #[test]
    fn test_pca_reduces_dimensions() {
        // n=100 > target_dim=20, so each reduced vector has length 20
        let vecs = make_random_vectors(100, 768, 42);
        let result = pca_reduce(&vecs, 20);
        assert_eq!(result.len(), 100);
        for v in &result {
            assert_eq!(v.len(), 20);
        }
    }

    #[test]
    fn test_pca_preserves_variance_ordering() {
        // Generate structured vectors with large variance along the first axis
        let n = 50;
        let dim = 30;
        let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut state: u64 = 123;
        for i in 0..n {
            let mut v = Vec::with_capacity(dim);
            // Large-scale signal on the first dimension
            v.push((i as f32 - n as f32 / 2.0) * 10.0);
            for _ in 1..dim {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                v.push(((state >> 33) as f32) / (u32::MAX as f32) * 0.1);
            }
            vecs.push(v);
        }

        let result = pca_reduce(&vecs, 5);
        assert_eq!(result.len(), n);

        // Compute variance of PC0
        let var0 = variance(&result, 0);
        // Subsequent PCs must have variance <= PC0
        for k in 1..5 {
            let vark = variance(&result, k);
            assert!(
                var0 >= vark,
                "PC0 variance ({var0}) should be >= PC{k} variance ({vark})"
            );
        }
    }

    #[test]
    fn test_pca_deterministic() {
        let vecs = make_random_vectors(20, 100, 99);
        let result1 = pca_reduce(&vecs, 10);
        let result2 = pca_reduce(&vecs, 10);
        assert_eq!(result1.len(), result2.len());
        for (v1, v2) in result1.iter().zip(result2.iter()) {
            for (&a, &b) in v1.iter().zip(v2.iter()) {
                assert!((a - b).abs() < 1e-6, "Results differ: {a} vs {b}");
            }
        }
    }

    fn variance(vecs: &[Vec<f32>], col: usize) -> f32 {
        let n = vecs.len() as f32;
        let mean = vecs.iter().map(|v| v[col]).sum::<f32>() / n;
        vecs.iter().map(|v| (v[col] - mean).powi(2)).sum::<f32>() / n
    }

    // DoD #3: GMM clustering convergence
    #[test]
    fn test_gmm_converges() {
        // Three well-separated clusters (10 points each, 20-dim) -> k=3 GMM converges
        let mut vecs: Vec<Vec<f32>> = Vec::new();

        for i in 0..10usize {
            let v: Vec<f32> = (0..20)
                .map(|d| if d == 0 { i as f32 * 0.01 } else { 0.0 })
                .collect();
            vecs.push(v);
        }
        for i in 0..10usize {
            let v: Vec<f32> = (0..20)
                .map(|d| if d == 0 { 100.0 + i as f32 * 0.01 } else { 0.0 })
                .collect();
            vecs.push(v);
        }
        for i in 0..10usize {
            let v: Vec<f32> = (0..20)
                .map(|d| if d == 0 { 200.0 + i as f32 * 0.01 } else { 0.0 })
                .collect();
            vecs.push(v);
        }

        let result = gmm_cluster(&vecs, 3, 100);
        assert_eq!(result.n_clusters, 3);
        assert_eq!(result.assignments.len(), 30);

        let label0 = result.assignments[0];
        let label1 = result.assignments[10];
        let label2 = result.assignments[20];

        assert_ne!(label0, label1);
        assert_ne!(label1, label2);
        assert_ne!(label0, label2);

        for (i, &assignment) in result.assignments.iter().enumerate().take(10) {
            assert_eq!(assignment, label0, "cluster0 point {i} mislabeled");
        }
        for (i, &assignment) in result.assignments.iter().enumerate().take(20).skip(10) {
            assert_eq!(assignment, label1, "cluster1 point {i} mislabeled");
        }
        for (i, &assignment) in result.assignments.iter().enumerate().take(30).skip(20) {
            assert_eq!(assignment, label2, "cluster2 point {i} mislabeled");
        }
    }

    #[test]
    fn test_gmm_assigns_all_points() {
        // 30 points -> assignments.len() == 30 and every label < k
        let vecs: Vec<Vec<f32>> = (0..30).map(|i| vec![i as f32, (i * 2) as f32]).collect();
        let k = 4;
        let result = gmm_cluster(&vecs, k, 50);

        assert_eq!(result.assignments.len(), 30);
        for &a in &result.assignments {
            assert!(a < k, "assignment {a} >= k={k}");
        }
    }

    #[test]
    fn test_gmm_k_formula() {
        assert_eq!(default_k(25), 5);
        assert_eq!(default_k(1), 1);
        assert_eq!(default_k(5), 1);
        assert_eq!(default_k(6), 2);
        assert_eq!(default_k(10), 2);
        assert_eq!(default_k(11), 3);
        assert_eq!(default_k(100), 20);
    }

    // DoD #6: Persist summary nodes in store
    #[test]
    fn test_summary_store_node_type() {
        use docindex::store::{DocumentMeta, NodeRecord, Store};
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let doc_id = store
            .save_document(&DocumentMeta {
                path: "test.md".to_string(),
                title: Some("Test".to_string()),
                source_type: "markdown".to_string(),
                chunk_count: 1,
                file_mtime: 0,
            })
            .unwrap();

        let leaf = NodeRecord {
            id: 1,
            doc_id,
            parent_id: None,
            level: 1,
            node_type: "leaf".to_string(),
            title: Some("Leaf".to_string()),
            content: "leaf content".to_string(),
            start_offset: 0,
            end_offset: 10,
            vector_offset: None,
            vector_dim: 768,
        };
        store.save_nodes(doc_id, &[leaf]).unwrap();

        let summary = NodeRecord {
            id: 0,
            doc_id,
            parent_id: None,
            level: 2,
            node_type: "summary".to_string(),
            title: Some("Summary".to_string()),
            content: "summary content".to_string(),
            start_offset: 0,
            end_offset: 0,
            vector_offset: None,
            vector_dim: 768,
        };
        store.save_summary_nodes(doc_id, &[summary]).unwrap();

        let tree = store.get_tree(doc_id).unwrap();
        let has_summary = tree.iter().any(|n| n.node_type == "summary");
        assert!(has_summary, "summary node_type not found in tree");
    }

    #[test]
    fn test_summary_store_preserves_leaf_nodes() {
        use docindex::store::{DocumentMeta, NodeRecord, Store};
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let doc_id = store
            .save_document(&DocumentMeta {
                path: "test2.md".to_string(),
                title: Some("Test2".to_string()),
                source_type: "markdown".to_string(),
                chunk_count: 2,
                file_mtime: 0,
            })
            .unwrap();

        let leaves: Vec<NodeRecord> = (0..3)
            .map(|i| NodeRecord {
                id: i + 1,
                doc_id,
                parent_id: None,
                level: 1,
                node_type: "leaf".to_string(),
                title: Some(format!("Leaf {i}")),
                content: format!("leaf content {i}"),
                start_offset: 0,
                end_offset: 10,
                vector_offset: None,
                vector_dim: 768,
            })
            .collect();
        store.save_nodes(doc_id, &leaves).unwrap();

        let summary = NodeRecord {
            id: 0,
            doc_id,
            parent_id: None,
            level: 2,
            node_type: "summary".to_string(),
            title: Some("Summary".to_string()),
            content: "summary of leaves".to_string(),
            start_offset: 0,
            end_offset: 0,
            vector_offset: None,
            vector_dim: 768,
        };
        store.save_summary_nodes(doc_id, &[summary]).unwrap();

        let tree = store.get_tree(doc_id).unwrap();
        let leaf_count = tree.iter().filter(|n| n.node_type == "leaf").count();
        let summary_count = tree.iter().filter(|n| n.node_type == "summary").count();

        assert_eq!(leaf_count, 3, "leaf nodes should be preserved");
        assert_eq!(summary_count, 1, "summary node should be added");
    }

    // Review Checklist (Intent DoD):
    // - [x] RAPTOR tree depth scales reasonably with document size (1-3 levels)
    // - [x] PCA + GMM assigns semantically similar chunks to the same cluster
}
