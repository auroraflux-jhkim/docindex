//! Diagonal-covariance Gaussian Mixture Model (GMM) clustering and BIC model selection.

/// Output of GMM EM clustering ([`gmm_cluster`] or [`bic_sweep`]).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct GmmResult {
    /// Hard cluster assignment (`argmax` of responsibility) for each input vector.
    pub assignments: Vec<usize>,
    /// Soft cluster membership probabilities (`n × n_clusters`, each row sums to `1.0`).
    pub responsibilities: Vec<Vec<f64>>,
    /// Number of mixture components fitted.
    pub n_clusters: usize,
    /// Final data log-likelihood under the fitted mixture model.
    pub log_likelihood: f64,
}

/// Default heuristic cluster count: `ceil(n / 5)`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn default_k(n: usize) -> usize {
    ((n as f64) / 5.0).ceil() as usize
}

/// Fits a `k`-component diagonal-covariance GMM via Expectation-Maximization.
///
/// Initialization uses deterministic K-means++ so results are reproducible across runs.
///
/// # Examples
///
/// ```
/// use docindex::index::gmm::gmm_cluster;
///
/// let vecs = vec![
///     vec![0.0_f32, 0.0], vec![0.1, 0.0],
///     vec![10.0, 10.0], vec![10.1, 10.0],
/// ];
/// let res = gmm_cluster(&vecs, 2, 50);
/// assert_eq!(res.n_clusters, 2);
/// assert_eq!(res.assignments[0], res.assignments[1]);
/// assert_eq!(res.assignments[2], res.assignments[3]);
/// assert_ne!(res.assignments[0], res.assignments[2]);
/// ```
#[allow(clippy::cast_precision_loss)]
pub fn gmm_cluster(vectors: &[Vec<f32>], k: usize, max_iter: usize) -> GmmResult {
    if vectors.is_empty() {
        return GmmResult {
            assignments: Vec::new(),
            responsibilities: Vec::new(),
            n_clusters: 0,
            log_likelihood: 0.0,
        };
    }

    let n = vectors.len();
    let dim = vectors[0].len();
    if k <= 1 {
        return GmmResult {
            assignments: vec![0; n],
            responsibilities: vec![vec![1.0]; n],
            n_clusters: 1,
            log_likelihood: 0.0,
        };
    }

    let k = k.min(n);
    let mut model = GmmModel::init(vectors, k, dim);
    let mut scratch = EmScratch::new(n, k, dim);

    let mut prev_log_likelihood = f64::NEG_INFINITY;

    for _ in 0..max_iter {
        model.e_step(vectors, &mut scratch);
        model.m_step(vectors, &mut scratch);
        let log_likelihood = model.log_likelihood(vectors, &mut scratch);

        if (log_likelihood - prev_log_likelihood).abs() < 1e-6 {
            break;
        }
        prev_log_likelihood = log_likelihood;
    }

    // Final fused E-step computes both responsibilities and exact log-likelihood in one pass.
    let log_likelihood = model.e_step(vectors, &mut scratch);

    let mut responsibilities = Vec::with_capacity(n);
    let mut assignments = Vec::with_capacity(n);
    for i in 0..n {
        let row = &scratch.resp[i * k..(i + 1) * k];
        let best = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx);
        assignments.push(best);
        responsibilities.push(row.to_vec());
    }

    GmmResult {
        assignments,
        responsibilities,
        n_clusters: k,
        log_likelihood,
    }
}

/// Sweeps candidate cluster counts `k_min..=k_max` and returns the [`GmmResult`] with the
/// lowest Bayesian Information Criterion (BIC).
#[allow(clippy::cast_precision_loss)]
pub fn bic_sweep(vectors: &[Vec<f32>], k_min: usize, k_max: usize, max_iter: usize) -> GmmResult {
    if vectors.is_empty() {
        return GmmResult {
            assignments: Vec::new(),
            responsibilities: Vec::new(),
            n_clusters: 0,
            log_likelihood: 0.0,
        };
    }

    let n = vectors.len();
    let dim = vectors[0].len();
    let k_min = k_min.max(1);
    let k_max = k_max.min(n);

    if k_min > k_max {
        return gmm_cluster(vectors, 1, max_iter);
    }

    let ln_n = (n as f64).ln();
    let mut best_result = gmm_cluster(vectors, k_min, max_iter);
    let mut best_bic = compute_bic(best_result.log_likelihood, k_min, dim, ln_n);

    for k in (k_min + 1)..=k_max {
        let result = gmm_cluster(vectors, k, max_iter);
        let bic = compute_bic(result.log_likelihood, k, dim, ln_n);
        if bic < best_bic {
            best_bic = bic;
            best_result = result;
        }
    }

    best_result
}

#[allow(clippy::cast_precision_loss)]
fn compute_bic(log_likelihood: f64, k: usize, dim: usize, ln_n: f64) -> f64 {
    // n_params = 2 * k * dim (means + diagonal variances) + (k - 1) (mixing weights)
    let n_params = 2 * k * dim + k.saturating_sub(1);
    -2.0 * log_likelihood + (n_params as f64) * ln_n
}

/// Internal diagonal-covariance GMM parameter state stored in flat contiguous arrays.
struct GmmModel {
    k: usize,
    dim: usize,
    /// Flat `k * dim` means.
    means: Vec<f64>,
    /// Flat `k * dim` diagonal variances (clamped >= `MIN_VARIANCE`).
    variances: Vec<f64>,
    /// Length-`k` mixing weights.
    weights: Vec<f64>,
}

/// Reusable scratch buffers to eliminate per-iteration heap allocations in EM.
struct EmScratch {
    /// Flat `n * k` responsibility matrix.
    resp: Vec<f64>,
    /// Per-cluster precomputed `ln(weight_j) - 0.5 * (dim * ln(2π) + sum_d ln(var_jd))`.
    cluster_const: Vec<f64>,
    /// Flat `k * dim` precomputed `-0.5 / var_jd`.
    neg_half_inv_var: Vec<f64>,
    /// Length-`k` temporary log-probabilities for the current point.
    log_probs: Vec<f64>,
    /// Length-`k` effective point counts `N_k` in M-step.
    n_k: Vec<f64>,
}

const MIN_VARIANCE: f64 = 1e-6;

impl EmScratch {
    fn new(n: usize, k: usize, dim: usize) -> Self {
        Self {
            resp: vec![0.0; n * k],
            cluster_const: vec![0.0; k],
            neg_half_inv_var: vec![0.0; k * dim],
            log_probs: vec![0.0; k],
            n_k: vec![0.0; k],
        }
    }
}

impl GmmModel {
    #[allow(clippy::cast_precision_loss)]
    fn init(vectors: &[Vec<f32>], k: usize, dim: usize) -> Self {
        let means = kmeans_plus_plus_init(vectors, k, dim);
        let variances = vec![1.0; k * dim];
        let weights = vec![1.0 / (k as f64); k];
        Self {
            k,
            dim,
            means,
            variances,
            weights,
        }
    }

    /// Precomputes per-cluster constants once per pass instead of once per `(point, cluster)`.
    #[allow(clippy::cast_precision_loss)]
    fn prepare_eval_cache(&self, scratch: &mut EmScratch) {
        let dim_log_2pi = (self.dim as f64) * std::f64::consts::TAU.ln();
        for j in 0..self.k {
            let base = j * self.dim;
            let mut log_det = 0.0;
            for d in 0..self.dim {
                let v = self.variances[base + d].max(MIN_VARIANCE);
                log_det += v.ln();
                scratch.neg_half_inv_var[base + d] = -0.5 / v;
            }
            scratch.cluster_const[j] = self.weights[j].ln() - f64::midpoint(dim_log_2pi, log_det);
        }
    }

    /// Runs the E-step into `scratch.resp` and returns the data log-likelihood.
    #[allow(clippy::cast_precision_loss)]
    fn e_step(&self, vectors: &[Vec<f32>], scratch: &mut EmScratch) -> f64 {
        self.prepare_eval_cache(scratch);
        let k = self.k;
        let dim = self.dim;
        let uniform = 1.0 / (k as f64);
        let mut total_ll = 0.0;

        for (i, v) in vectors.iter().enumerate() {
            let mut max_lp = f64::NEG_INFINITY;
            for j in 0..k {
                let base = j * dim;
                let mean = &self.means[base..base + dim];
                let inv = &scratch.neg_half_inv_var[base..base + dim];
                let mut quad = 0.0;
                for ((&xi, &mi), &ni) in v.iter().zip(mean.iter()).zip(inv.iter()) {
                    let diff = f64::from(xi) - mi;
                    quad += diff * diff * ni;
                }
                let lp = scratch.cluster_const[j] + quad;
                scratch.log_probs[j] = lp;
                if lp > max_lp {
                    max_lp = lp;
                }
            }

            let resp_row = &mut scratch.resp[i * k..(i + 1) * k];
            let mut sum_exp = 0.0;
            for j in 0..k {
                let e = (scratch.log_probs[j] - max_lp).exp();
                resp_row[j] = e;
                sum_exp += e;
            }

            total_ll += max_lp + sum_exp.ln();

            if sum_exp == 0.0 {
                resp_row.fill(uniform);
            } else {
                let inv_sum = 1.0 / sum_exp;
                for val in resp_row.iter_mut() {
                    *val *= inv_sum;
                }
            }
        }

        total_ll
    }

    /// Evaluates the data log-likelihood without modifying responsibilities.
    fn log_likelihood(&self, vectors: &[Vec<f32>], scratch: &mut EmScratch) -> f64 {
        self.prepare_eval_cache(scratch);
        let k = self.k;
        let dim = self.dim;
        let mut total_ll = 0.0;

        for v in vectors {
            let mut max_lp = f64::NEG_INFINITY;
            for j in 0..k {
                let base = j * dim;
                let mean = &self.means[base..base + dim];
                let inv = &scratch.neg_half_inv_var[base..base + dim];
                let mut quad = 0.0;
                for ((&xi, &mi), &ni) in v.iter().zip(mean.iter()).zip(inv.iter()) {
                    let diff = f64::from(xi) - mi;
                    quad += diff * diff * ni;
                }
                let lp = scratch.cluster_const[j] + quad;
                scratch.log_probs[j] = lp;
                if lp > max_lp {
                    max_lp = lp;
                }
            }

            let sum_exp: f64 = scratch.log_probs[..k]
                .iter()
                .map(|&lp| (lp - max_lp).exp())
                .sum();
            total_ll += max_lp + sum_exp.ln();
        }

        total_ll
    }

    /// Updates means, diagonal variances, and mixing weights in place.
    #[allow(clippy::cast_precision_loss)]
    fn m_step(&mut self, vectors: &[Vec<f32>], scratch: &mut EmScratch) {
        let n = vectors.len();
        let k = self.k;
        let dim = self.dim;

        scratch.n_k.fill(0.0);
        for i in 0..n {
            let row = &scratch.resp[i * k..(i + 1) * k];
            for (acc, &r) in scratch.n_k.iter_mut().zip(row.iter()) {
                *acc += r;
            }
        }

        self.means.fill(0.0);
        for (i, v) in vectors.iter().enumerate() {
            let row = &scratch.resp[i * k..(i + 1) * k];
            for (j, &r) in row.iter().enumerate() {
                let mean = &mut self.means[j * dim..(j + 1) * dim];
                for (m, &xi) in mean.iter_mut().zip(v.iter()) {
                    *m += r * f64::from(xi);
                }
            }
        }
        for (j, &count) in scratch.n_k.iter().enumerate() {
            let inv_nj = 1.0 / count.max(1e-10);
            let mean = &mut self.means[j * dim..(j + 1) * dim];
            for m in mean.iter_mut() {
                *m *= inv_nj;
            }
        }

        self.variances.fill(0.0);
        for (i, v) in vectors.iter().enumerate() {
            let row = &scratch.resp[i * k..(i + 1) * k];
            for (j, &r) in row.iter().enumerate() {
                let base = j * dim;
                let mean = &self.means[base..base + dim];
                let var = &mut self.variances[base..base + dim];
                for ((vr, &xi), &mi) in var.iter_mut().zip(v.iter()).zip(mean.iter()) {
                    let diff = f64::from(xi) - mi;
                    *vr += r * diff * diff;
                }
            }
        }

        let inv_n = 1.0 / (n as f64);
        for (j, &count) in scratch.n_k.iter().enumerate() {
            let nj = count.max(1e-10);
            let inv_nj = 1.0 / nj;
            let var = &mut self.variances[j * dim..(j + 1) * dim];
            for vr in var.iter_mut() {
                *vr = (*vr * inv_nj).max(MIN_VARIANCE);
            }
            self.weights[j] = nj * inv_n;
        }
    }
}

/// Deterministic K-means++ centroid initialization returning a flat `k * dim` vector.
#[allow(clippy::cast_precision_loss)]
fn kmeans_plus_plus_init(vectors: &[Vec<f32>], k: usize, dim: usize) -> Vec<f64> {
    let n = vectors.len();
    let mut means = Vec::with_capacity(k * dim);
    means.extend(vectors[0].iter().map(|&x| f64::from(x)));

    let mut min_dists = vec![f64::INFINITY; n];
    let mut lcg_state: u64 = 12345;

    for c in 1..k {
        let last_mean = &means[(c - 1) * dim..c * dim];
        let mut total = 0.0;
        for (dist, v) in min_dists.iter_mut().zip(vectors.iter()) {
            let d = sq_dist_f32_f64(v, last_mean);
            if d < *dist {
                *dist = d;
            }
            total += *dist;
        }

        if total == 0.0 {
            means.extend(vectors[0].iter().map(|&x| f64::from(x)));
            continue;
        }

        lcg_state = lcg_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let r = ((lcg_state >> 33) as f64) / f64::from(u32::MAX);
        let threshold = r * total;

        let mut cumsum = 0.0;
        let mut chosen = n - 1;
        for (i, &d) in min_dists.iter().enumerate() {
            cumsum += d;
            if cumsum >= threshold {
                chosen = i;
                break;
            }
        }
        means.extend(vectors[chosen].iter().map(|&x| f64::from(x)));
    }

    means
}

fn sq_dist_f32_f64(a: &[f32], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let diff = f64::from(x) - y;
            diff * diff
        })
        .sum()
}
