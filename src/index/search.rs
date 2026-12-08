use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::store::Store;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SearchStrategy {
    #[default]
    Collapsed,
    Tree,
}

impl std::str::FromStr for SearchStrategy {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "collapsed" => Ok(Self::Collapsed),
            "tree" => Ok(Self::Tree),
            _ => anyhow::bail!("unknown search strategy: {s}"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub doc_id: i64,
    pub node_id: i64,
    pub content: String,
    pub path: String,
    pub title: Option<String>,
    pub score: f32,
}

/// Hierarchical tree traversal search using EMA path scores.
/// Walks from the highest level (summaries) down to leaves, accumulating `path_score`.
pub fn tree_traversal_search(
    query_vec: &[f32],
    store: &Store,
    doc_id: i64,
    top_k: usize,
    alpha: f32,
) -> Result<Vec<SearchResult>> {
    let dim = store.vector_dim();
    let nodes = store.get_tree(doc_id)?;

    if nodes.is_empty() {
        return Ok(Vec::new());
    }

    let doc_path = match store.get_document_path(doc_id)? {
        Some(p) => p,
        None => return Ok(Vec::new()),
    };

    // Load vectors once
    let all_vecs = store.load_all_vectors()?;

    // Group nodes by level: higher level = summary, level 0 = leaf
    let max_level = nodes.iter().map(|n| n.level).max().unwrap_or(0);

    // Map of node_id -> accumulated path_score
    let mut path_scores: std::collections::HashMap<i64, f32> = std::collections::HashMap::new();

    // Traverse from highest level downward
    for current_level in (0..=max_level).rev() {
        let level_nodes: Vec<&crate::store::NodeRecord> =
            nodes.iter().filter(|n| n.level == current_level).collect();

        for node in level_nodes {
            // Skip nodes without vectors
            let node_vec = match node.vector_offset {
                Some(offset) => match Store::vector_slice_from(&all_vecs, offset as usize, dim) {
                    Ok(v) => v,
                    Err(_) => continue,
                },
                None => continue,
            };

            let cosine = CollapsedSearch::cosine_similarity(query_vec, node_vec);

            // Compute EMA using parent's path_score
            let parent_score = node
                .parent_id
                .and_then(|pid| path_scores.get(&pid).copied())
                .unwrap_or(cosine); // root nodes start with raw cosine

            let path_score = if node.parent_id.is_none() || current_level == max_level {
                // Top-level or root node keeps raw cosine similarity
                cosine
            } else {
                alpha * parent_score + (1.0 - alpha) * cosine
            };

            path_scores.insert(node.id, path_score);
        }
    }

    // Return top_k leaf nodes sorted by path_score (preferring level 0)
    let mut candidates: Vec<(&crate::store::NodeRecord, f32)> = nodes
        .iter()
        .filter_map(|n| path_scores.get(&n.id).map(|&s| (n, s)))
        .filter(|(n, _)| n.level == 0) // leaves only
        .collect();

    // Fall back to all nodes with vectors if no level-0 leaves exist
    if candidates.is_empty() {
        candidates = nodes
            .iter()
            .filter_map(|n| path_scores.get(&n.id).map(|&s| (n, s)))
            .collect();
    }

    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    candidates.truncate(top_k);

    let results = candidates
        .into_iter()
        .map(|(node, score)| SearchResult {
            doc_id: node.doc_id,
            node_id: node.id,
            content: node.content.clone(),
            path: doc_path.clone(),
            title: node.title.clone(),
            score,
        })
        .collect();

    Ok(results)
}

pub struct CollapsedSearch;

impl CollapsedSearch {
    /// Compute cosine similarity between two equal-length vectors.
    pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "vectors must have equal dimension");
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }
        dot / (norm_a * norm_b)
    }

    /// Search all_vectors for the top-k most similar to query_vec.
    /// all_vectors is a flat array of shape [n_nodes * dim].
    pub fn search(
        query_vec: &[f32],
        all_vectors: &[f32],
        dim: usize,
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        if all_vectors.is_empty() || dim == 0 {
            return Ok(Vec::new());
        }

        let n = all_vectors.len() / dim;
        let mut scores: Vec<(usize, f32)> = (0..n)
            .map(|i| {
                let v = &all_vectors[i * dim..(i + 1) * dim];
                let score = Self::cosine_similarity(query_vec, v);
                (i, score)
            })
            .collect();

        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scores.truncate(top_k);
        Ok(scores)
    }
}
