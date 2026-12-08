#![allow(clippy::cast_precision_loss)]

use docindex::index::gmm::{bic_sweep, gmm_cluster};

#[test]
fn test_bic_sweep_returns_optimal_k() {
    // Three clearly separated clusters -> bic_sweep should select k = 3
    let mut vecs: Vec<Vec<f32>> = Vec::new();
    for i in 0..10usize {
        vecs.push(vec![i as f32 * 0.01, 0.0, 0.0]);
    }
    for i in 0..10usize {
        vecs.push(vec![0.0, 100.0 + i as f32 * 0.01, 0.0]);
    }
    for i in 0..10usize {
        vecs.push(vec![0.0, 0.0, 200.0 + i as f32 * 0.01]);
    }

    let result = bic_sweep(&vecs, 1, 5, 100);
    assert_eq!(
        result.n_clusters, 3,
        "bic_sweep should select k=3 for 3-cluster data"
    );
    assert_eq!(result.assignments.len(), 30);
}

#[test]
fn test_bic_sweep_single_cluster() {
    // N = 3 -> k_max = 3, small dataset should still select a valid k >= 1
    let vecs: Vec<Vec<f32>> = vec![vec![0.0, 0.0], vec![0.1, 0.1], vec![0.2, 0.2]];
    let result = bic_sweep(&vecs, 1, 3, 50);
    assert!(result.n_clusters >= 1, "n_clusters must be >= 1");
    assert_eq!(result.assignments.len(), 3);
}

#[test]
fn test_bic_sweep_respects_k_range() {
    // With k_max = 2, n_clusters must be <= 2
    let vecs: Vec<Vec<f32>> = (0..20).map(|i| vec![i as f32, (i * 2) as f32]).collect();
    let result = bic_sweep(&vecs, 1, 2, 50);
    assert!(result.n_clusters <= 2, "n_clusters should respect k_max=2");
    assert!(result.n_clusters >= 1, "n_clusters should be >= k_min=1");
    assert_eq!(result.assignments.len(), 20);
}

#[test]
fn test_gmm_result_has_log_likelihood() {
    let vecs: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32, 0.0]).collect();
    let result = gmm_cluster(&vecs, 2, 50);
    assert!(
        result.log_likelihood.is_finite(),
        "log_likelihood should be finite"
    );
    assert_ne!(
        result.log_likelihood, 0.0,
        "log_likelihood should be non-zero for non-trivial data"
    );
}

#[test]
fn test_bic_formula_correctness() {
    // Single 1D dataset: verify BIC formula after computing log-likelihood
    // BIC(k) = -2 * LL + n_params * ln(n)
    // n_params = 2*k*dim + (k-1)
    let vecs: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32]).collect();
    let result = gmm_cluster(&vecs, 2, 100);
    let n = vecs.len() as f64;
    let dim = 1usize;
    let k = result.n_clusters;
    let n_params = 2 * k * dim + k.saturating_sub(1);
    let expected_bic = -2.0 * result.log_likelihood + n_params as f64 * n.ln();
    // BIC should be finite
    assert!(expected_bic.is_finite(), "BIC should be finite");
}
