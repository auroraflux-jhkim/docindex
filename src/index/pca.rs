use nalgebra::{DMatrix, DVector};

/// PCA dimensionality reduction: project vectors (e.g., 768-dim) down to `target_dim`.
/// `vectors`: slice where each element is an input vector (`Vec<f32>`).
/// `target_dim`: desired output dimensionality (typically 20).
/// Returns the reduced vectors.
pub fn pca_reduce(vectors: &[Vec<f32>], target_dim: usize) -> Vec<Vec<f32>> {
    let n = vectors.len();
    if n == 0 {
        return Vec::new();
    }

    let d = vectors[0].len();
    let actual_dim = target_dim.min(n).min(d);

    // Convert f32 -> f64 and build a row-major DMatrix (n rows x d cols)
    let data: Vec<f64> = vectors
        .iter()
        .flat_map(|v| v.iter().map(|&x| x as f64))
        .collect();
    let mut x = DMatrix::from_row_slice(n, d, &data);

    // 1. Mean-center columns
    let mean = column_means(&x);
    for mut row in x.row_iter_mut() {
        for j in 0..d {
            row[j] -= mean[j];
        }
    }

    // 2. Compute covariance matrix: X^T * X / n
    let cov = x.transpose() * &x / n as f64;

    // 3. Eigendecomposition via SymmetricEigen
    let eigen = nalgebra::linalg::SymmetricEigen::new(cov);

    // 4. Sort eigenvalues descending and take the top `actual_dim` eigenvectors
    let mut eigen_pairs: Vec<(f64, DVector<f64>)> = eigen
        .eigenvalues
        .iter()
        .enumerate()
        .map(|(i, &val)| (val, eigen.eigenvectors.column(i).into()))
        .collect();
    eigen_pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

    // Build projection matrix from top `actual_dim` eigenvectors (d x actual_dim)
    let proj = DMatrix::from_columns(
        &eigen_pairs[..actual_dim]
            .iter()
            .map(|(_, v)| v.clone())
            .collect::<Vec<_>>(),
    );

    // 5. Project: X_centered * proj
    let projected = x * proj;

    // Convert f64 -> f32 and return
    (0..n)
        .map(|i| (0..actual_dim).map(|j| projected[(i, j)] as f32).collect())
        .collect()
}

fn column_means(x: &DMatrix<f64>) -> Vec<f64> {
    let n = x.nrows();
    let d = x.ncols();
    (0..d).map(|j| x.column(j).sum() / n as f64).collect()
}
