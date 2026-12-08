//! Principal Component Analysis (PCA) dimensionality reduction.
//!
//! Automatically chooses between the dual `n × n` Gram matrix (`X Xᵀ / n`) when `n < d`
//! and the primal `d × d` covariance matrix (`Xᵀ X / n`) when `n >= d`. Both formulations
//! are mathematically equivalent (up to eigenvector sign), while the dual path reduces
//! eigendecomposition from `O(d³)` to `O(n³)` when reducing high-dimensional embeddings
//! for small-to-medium document sets.

use nalgebra::DMatrix;

/// Reduces `vectors` (each of dimension `d`) to `target_dim` principal components.
///
/// Output dimensionality is `target_dim.min(n).min(d)`. Returns an empty `Vec` if `vectors`
/// is empty, or `n` empty vectors if `target_dim == 0` or `d == 0`.
///
/// # Examples
///
/// ```
/// use docindex::index::pca::pca_reduce;
///
/// let vecs = vec![
///     vec![1.0_f32, 0.0, 0.0],
///     vec![2.0, 0.1, 0.0],
///     vec![3.0, -0.1, 0.0],
///     vec![4.0, 0.0, 0.0],
/// ];
/// let reduced = pca_reduce(&vecs, 2);
/// assert_eq!(reduced.len(), 4);
/// assert_eq!(reduced[0].len(), 2);
/// ```
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn pca_reduce(vectors: &[Vec<f32>], target_dim: usize) -> Vec<Vec<f32>> {
    let n = vectors.len();
    if n == 0 {
        return Vec::new();
    }

    let d = vectors[0].len();
    let actual_dim = target_dim.min(n).min(d);
    if actual_dim == 0 {
        return vec![Vec::new(); n];
    }

    let x = centered_matrix(vectors, n, d);

    if n < d {
        project_dual_gram(&x, n, actual_dim)
    } else {
        project_primal_covariance(&x, n, actual_dim)
    }
}

/// Builds the mean-centered `n × d` matrix `X` in `f64` precision.
#[allow(clippy::cast_precision_loss)]
fn centered_matrix(vectors: &[Vec<f32>], n: usize, d: usize) -> DMatrix<f64> {
    let mut means = vec![0.0_f64; d];
    for row in vectors {
        for (mean, &val) in means.iter_mut().zip(row.iter()) {
            *mean += f64::from(val);
        }
    }
    let inv_n = 1.0 / (n as f64);
    for mean in &mut means {
        *mean *= inv_n;
    }

    // DMatrix is column-major; populate directly in column-major order to avoid a row-slice copy.
    DMatrix::from_fn(n, d, |i, j| {
        let val = vectors[i].get(j).copied().unwrap_or(0.0);
        f64::from(val) - means[j]
    })
}

/// Dual Gram PCA for `n < d`: eigendecompose `G = X Xᵀ / n` (`n × n`).
///
/// For each positive eigenvalue `λ_k` with unit eigenvector `u_k` of `G`, the primal
/// eigenvector is `v_k = Xᵀ u_k / sqrt(n λ_k)`, so the projected coordinate is simply
/// `X v_k = sqrt(n λ_k) u_k` without ever forming `d × d` matrices.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn project_dual_gram(x: &DMatrix<f64>, n: usize, actual_dim: usize) -> Vec<Vec<f32>> {
    let n_f64 = n as f64;
    let gram = (x * x.transpose()) / n_f64;
    let eigen = nalgebra::linalg::SymmetricEigen::new(gram);

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| eigen.eigenvalues[b].total_cmp(&eigen.eigenvalues[a]));

    let scales: Vec<f64> = order[..actual_dim]
        .iter()
        .map(|&idx| {
            let lambda = eigen.eigenvalues[idx];
            if lambda > 0.0 {
                (n_f64 * lambda).sqrt()
            } else {
                0.0
            }
        })
        .collect();

    (0..n)
        .map(|i| {
            order[..actual_dim]
                .iter()
                .zip(scales.iter())
                .map(|(&col_idx, &scale)| (eigen.eigenvectors[(i, col_idx)] * scale) as f32)
                .collect()
        })
        .collect()
}

/// Primal covariance PCA for `n >= d`: eigendecompose `C = Xᵀ X / n` (`d × d`).
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn project_primal_covariance(x: &DMatrix<f64>, n: usize, actual_dim: usize) -> Vec<Vec<f32>> {
    let d = x.ncols();
    let cov = x.tr_mul(x) / (n as f64);
    let eigen = nalgebra::linalg::SymmetricEigen::new(cov);

    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&a, &b| eigen.eigenvalues[b].total_cmp(&eigen.eigenvalues[a]));

    let proj = DMatrix::from_fn(d, actual_dim, |row, k| eigen.eigenvectors[(row, order[k])]);
    let projected = x * proj;

    (0..n)
        .map(|i| (0..actual_dim).map(|j| projected[(i, j)] as f32).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::cast_precision_loss)]
    fn make_vectors(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                (0..dim)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        ((state >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn dual_and_primal_match_variances_and_pairwise_distances() {
        let vecs = make_vectors(15, 40, 77);
        let x = centered_matrix(&vecs, 15, 40);
        let dual = project_dual_gram(&x, 15, 10);
        let primal = project_primal_covariance(&x, 15, 10);

        // Column-wise variances must match closely (invariant to eigenvector sign flips).
        for col in 0..10 {
            let var_d: f64 = dual.iter().map(|r| f64::from(r[col]).powi(2)).sum::<f64>() / 15.0;
            let var_p: f64 = primal
                .iter()
                .map(|r| f64::from(r[col]).powi(2))
                .sum::<f64>()
                / 15.0;
            assert!(
                (var_d - var_p).abs() < 1e-4,
                "col {col} variance mismatch: dual={var_d} primal={var_p}"
            );
        }

        // Pairwise squared Euclidean distances in projected space must also match.
        for i in 0..15 {
            for j in (i + 1)..15 {
                let d_dual: f64 = dual[i]
                    .iter()
                    .zip(&dual[j])
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                    .sum();
                let d_primal: f64 = primal[i]
                    .iter()
                    .zip(&primal[j])
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                    .sum();
                assert!(
                    (d_dual - d_primal).abs() < 1e-3,
                    "pair ({i},{j}) distance mismatch: dual={d_dual} primal={d_primal}"
                );
            }
        }
    }

    #[test]
    fn edge_cases_empty_and_zero_target() {
        assert!(pca_reduce(&[], 10).is_empty());
        let vecs = vec![vec![1.0_f32, 2.0], vec![3.0, 4.0]];
        assert_eq!(pca_reduce(&vecs, 0), vec![Vec::<f32>::new(), Vec::new()]);
        assert_eq!(pca_reduce(&vecs, 10)[0].len(), 2);
    }
}
