#![allow(clippy::cast_precision_loss)]

use docindex::index::gmm::gmm_cluster;

#[test]
fn test_gmm_result_has_responsibilities() {
    let vecs: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32, 0.0]).collect();
    let result = gmm_cluster(&vecs, 2, 50);
    assert_eq!(
        result.responsibilities.len(),
        10,
        "responsibilities row count should match n"
    );
    for row in &result.responsibilities {
        assert_eq!(row.len(), 2, "each row should have k=2 entries");
    }
}

#[test]
fn test_responsibilities_sum_to_one() {
    let vecs: Vec<Vec<f32>> = (0..15).map(|i| vec![i as f32, (i * 3) as f32]).collect();
    let result = gmm_cluster(&vecs, 3, 100);
    for (i, row) in result.responsibilities.iter().enumerate() {
        let sum: f64 = row.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-9,
            "responsibilities[{i}] sum = {sum}, expected ~1.0"
        );
    }
}

#[test]
fn test_responsibilities_match_assignments() {
    let vecs: Vec<Vec<f32>> = (0..15).map(|i| vec![i as f32, 0.0]).collect();
    let result = gmm_cluster(&vecs, 3, 100);
    for (i, row) in result.responsibilities.iter().enumerate() {
        let argmax = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(j, _)| j);
        assert_eq!(
            argmax, result.assignments[i],
            "argmax(responsibilities[{i}])={argmax} != assignments[{i}]={}",
            result.assignments[i]
        );
    }
}

#[test]
fn test_soft_membership_backward_compat() {
    // assignments field remains valid (backward compatibility)
    let vecs: Vec<Vec<f32>> = (0..20).map(|i| vec![i as f32]).collect();
    let result = gmm_cluster(&vecs, 4, 50);
    assert_eq!(result.assignments.len(), 20);
    for &a in &result.assignments {
        assert!(a < result.n_clusters, "assignment {a} out of range");
    }
    // New fields are also populated
    assert_eq!(result.responsibilities.len(), 20);
    assert!(result.log_likelihood.is_finite());
}
