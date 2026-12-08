pub struct GmmResult {
    pub assignments: Vec<usize>,
    pub responsibilities: Vec<Vec<f64>>,
    pub n_clusters: usize,
    pub log_likelihood: f64,
}

pub fn default_k(n: usize) -> usize {
    ((n as f64) / 5.0).ceil() as usize
}

pub fn gmm_cluster(vectors: &[Vec<f32>], k: usize, max_iter: usize) -> GmmResult {
    if vectors.is_empty() {
        return GmmResult {
            assignments: vec![],
            responsibilities: vec![],
            n_clusters: 0,
            log_likelihood: 0.0,
        };
    }
    if k == 0 {
        let n = vectors.len();
        return GmmResult {
            assignments: vec![0; n],
            responsibilities: vec![vec![1.0]; n],
            n_clusters: 1,
            log_likelihood: 0.0,
        };
    }
    if k == 1 {
        let n = vectors.len();
        return GmmResult {
            assignments: vec![0; n],
            responsibilities: vec![vec![1.0]; n],
            n_clusters: 1,
            log_likelihood: 0.0,
        };
    }

    let n = vectors.len();
    let dim = vectors[0].len();
    let k = k.min(n);

    // K-means++ initialization
    let mut means = kmeans_plus_plus_init(vectors, k);
    // Diagonal covariance (per-dimension variance): initialized to 1.0
    let mut variances: Vec<Vec<f64>> = vec![vec![1.0; dim]; k];
    // Mixing weights
    let mut weights: Vec<f64> = vec![1.0 / k as f64; k];

    let mut prev_log_likelihood = f64::NEG_INFINITY;

    for _ in 0..max_iter {
        // E-step
        let responsibilities = e_step(vectors, &means, &variances, &weights, k, dim);

        // M-step
        m_step(
            vectors,
            &responsibilities,
            &mut means,
            &mut variances,
            &mut weights,
            k,
            n,
            dim,
        );

        // Compute log-likelihood using parameters updated by the M-step
        let log_likelihood = compute_log_likelihood(vectors, &means, &variances, &weights, k, dim);

        // Convergence check
        if (log_likelihood - prev_log_likelihood).abs() < 1e-6 {
            break;
        }
        prev_log_likelihood = log_likelihood;
    }

    // Hard assignment: argmax of responsibility
    let final_resp = e_step(vectors, &means, &variances, &weights, k, dim);
    let assignments: Vec<usize> = final_resp
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0)
        })
        .collect();

    let log_likelihood = compute_log_likelihood(vectors, &means, &variances, &weights, k, dim);

    GmmResult {
        assignments,
        responsibilities: final_resp,
        n_clusters: k,
        log_likelihood,
    }
}

fn kmeans_plus_plus_init(vectors: &[Vec<f32>], k: usize) -> Vec<Vec<f64>> {
    let n = vectors.len();
    let mut means: Vec<Vec<f64>> = Vec::with_capacity(k);

    // First centroid: deterministic seed (index 0)
    means.push(vectors[0].iter().map(|&x| x as f64).collect());

    let mut lcg_state: u64 = 12345;

    for _ in 1..k {
        // Squared distance from each point to the nearest existing centroid
        let distances: Vec<f64> = vectors
            .iter()
            .map(|v| {
                means
                    .iter()
                    .map(|m| sq_dist_f32_f64(v, m))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();

        let total: f64 = distances.iter().sum();
        if total == 0.0 {
            means.push(vectors[0].iter().map(|&x| x as f64).collect());
            continue;
        }

        // Weighted sampling using an LCG PRNG
        lcg_state = lcg_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (lcg_state >> 33) as f64 / (u32::MAX as f64);
        let threshold = r * total;

        let mut cumsum = 0.0;
        let mut chosen = n - 1;
        for (i, &d) in distances.iter().enumerate() {
            cumsum += d;
            if cumsum >= threshold {
                chosen = i;
                break;
            }
        }
        means.push(vectors[chosen].iter().map(|&x| x as f64).collect());
    }

    means
}

fn sq_dist_f32_f64(a: &[f32], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64 - y).powi(2))
        .sum()
}

fn log_gaussian_diag(x: &[f32], mean: &[f64], var: &[f64]) -> f64 {
    let dim = x.len() as f64;
    let log_2pi = (2.0 * std::f64::consts::PI).ln();

    let mut log_det = 0.0;
    let mut mahal = 0.0;
    for ((&xi, &mi), &vi) in x.iter().zip(mean.iter()).zip(var.iter()) {
        let v = vi.max(1e-6);
        log_det += v.ln();
        mahal += (xi as f64 - mi).powi(2) / v;
    }

    -0.5 * (dim * log_2pi + log_det + mahal)
}

fn e_step(
    vectors: &[Vec<f32>],
    means: &[Vec<f64>],
    variances: &[Vec<f64>],
    weights: &[f64],
    k: usize,
    _dim: usize,
) -> Vec<Vec<f64>> {
    vectors
        .iter()
        .map(|v| {
            // Compute in log-space for numerical stability
            let log_probs: Vec<f64> = (0..k)
                .map(|j| weights[j].ln() + log_gaussian_diag(v, &means[j], &variances[j]))
                .collect();

            let max_lp = log_probs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exp_probs: Vec<f64> = log_probs.iter().map(|&lp| (lp - max_lp).exp()).collect();
            let sum: f64 = exp_probs.iter().sum();

            if sum == 0.0 {
                let uniform = 1.0 / k as f64;
                vec![uniform; k]
            } else {
                exp_probs.iter().map(|&p| p / sum).collect()
            }
        })
        .collect()
}

fn compute_log_likelihood(
    vectors: &[Vec<f32>],
    means: &[Vec<f64>],
    variances: &[Vec<f64>],
    weights: &[f64],
    k: usize,
    _dim: usize,
) -> f64 {
    vectors
        .iter()
        .map(|v| {
            let log_probs: Vec<f64> = (0..k)
                .map(|j| weights[j].ln() + log_gaussian_diag(v, &means[j], &variances[j]))
                .collect();
            let max_lp = log_probs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = log_probs.iter().map(|&lp| (lp - max_lp).exp()).sum();
            max_lp + sum_exp.ln()
        })
        .sum()
}

pub fn bic_sweep(vectors: &[Vec<f32>], k_min: usize, k_max: usize, max_iter: usize) -> GmmResult {
    if vectors.is_empty() {
        return GmmResult {
            assignments: vec![],
            responsibilities: vec![],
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

    let mut best_result = gmm_cluster(vectors, k_min, max_iter);
    let n_params_init = 2 * k_min * dim + k_min.saturating_sub(1);
    let mut best_bic = -2.0 * best_result.log_likelihood + n_params_init as f64 * (n as f64).ln();

    for k in (k_min + 1)..=k_max {
        let result = gmm_cluster(vectors, k, max_iter);
        // n_params = 2 * k * dim (means + variances) + (k-1) (mixing weights)
        let n_params = 2 * k * dim + k.saturating_sub(1);
        let bic = -2.0 * result.log_likelihood + n_params as f64 * (n as f64).ln();
        if bic < best_bic {
            best_bic = bic;
            best_result = result;
        }
    }

    best_result
}

#[allow(clippy::too_many_arguments)]
fn m_step(
    vectors: &[Vec<f32>],
    responsibilities: &[Vec<f64>],
    means: &mut [Vec<f64>],
    variances: &mut [Vec<f64>],
    weights: &mut [f64],
    k: usize,
    n: usize,
    dim: usize,
) {
    let n_k: Vec<f64> = (0..k)
        .map(|j| responsibilities.iter().map(|r| r[j]).sum())
        .collect();

    for j in 0..k {
        let nj = n_k[j].max(1e-10);

        // Update mean
        let mut new_mean = vec![0.0f64; dim];
        for (i, v) in vectors.iter().enumerate() {
            let r = responsibilities[i][j];
            for d in 0..dim {
                new_mean[d] += r * v[d] as f64;
            }
        }
        for val in new_mean.iter_mut() {
            *val /= nj;
        }

        // Update diagonal variance
        let mut new_var = vec![0.0f64; dim];
        for (i, v) in vectors.iter().enumerate() {
            let r = responsibilities[i][j];
            for d in 0..dim {
                let diff = v[d] as f64 - new_mean[d];
                new_var[d] += r * diff * diff;
            }
        }
        for val in new_var.iter_mut() {
            *val = (*val / nj).max(1e-6);
        }

        means[j] = new_mean;
        variances[j] = new_var;
        weights[j] = nj / n as f64;
    }
}
