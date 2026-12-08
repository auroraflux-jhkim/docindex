//! Vector similarity search: collapsed-tree search and EMA hierarchical tree traversal.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::store::{NodeRecord, Store};
use crate::types::{DocId, NodeId};

/// Strategy used for vector retrieval across the document tree.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SearchStrategy {
    /// Flat cosine similarity across all indexed nodes (leaves and summaries).
    #[default]
    Collapsed,
    /// Top-down hierarchical traversal accumulating EMA path relevance scores.
    Tree,
}

impl SearchStrategy {
    /// Returns the canonical lowercase name of this strategy.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Collapsed => "collapsed",
            Self::Tree => "tree",
        }
    }
}

impl fmt::Display for SearchStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SearchStrategy {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("collapsed") {
            Ok(Self::Collapsed)
        } else if s.eq_ignore_ascii_case("tree") {
            Ok(Self::Tree)
        } else {
            Err(Error::InvalidSearchStrategy(s.to_string()))
        }
    }
}

/// Enriched search hit returned by CLI `--json`, HTTP `/search`, MCP `search`, and library APIs.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    /// Owning document ID.
    pub doc_id: DocId,
    /// Matched node ID.
    pub node_id: NodeId,
    /// Node text content.
    pub content: String,
    /// Source document file path.
    pub path: String,
    /// Optional section or summary title.
    pub title: Option<String>,
    /// Relevance score (RRF score in hybrid mode, BM25 in FTS-only mode, or EMA path score).
    pub score: f32,
}

impl SearchResult {
    /// Creates a new [`SearchResult`].
    pub fn new(
        doc_id: DocId,
        node_id: NodeId,
        content: impl Into<String>,
        path: impl Into<String>,
        title: Option<String>,
        score: f32,
    ) -> Self {
        Self {
            doc_id,
            node_id,
            content: content.into(),
            path: path.into(),
            title,
            score,
        }
    }
}

/// Computes cosine similarity between two slices.
///
/// Returns `0.0` if either vector is empty, has zero norm, or if their lengths differ.
///
/// # Examples
///
/// ```
/// use docindex::index::search::cosine_similarity;
///
/// assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
/// assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
/// ```
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let norm_a = l2_norm(a);
    if norm_a < 1e-10 {
        return 0.0;
    }
    cosine_with_precomputed_norm(a, norm_a, b)
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt()
}

fn cosine_with_precomputed_norm(query: &[f32], query_norm: f32, candidate: &[f32]) -> f32 {
    let mut dot = 0.0_f32;
    let mut cand_norm_sq = 0.0_f32;
    for (&x, &y) in query.iter().zip(candidate.iter()) {
        dot += x * y;
        cand_norm_sq += y * y;
    }
    let cand_norm = cand_norm_sq.sqrt();
    if cand_norm < 1e-10 {
        return 0.0;
    }
    dot / (query_norm * cand_norm)
}

/// Hierarchical tree traversal search using EMA path relevance scores.
///
/// Walks from the highest level (summaries) down to level-0 leaves, accumulating
/// `path_score = alpha * parent_score + (1 - alpha) * cosine`.
///
/// # Errors
///
/// Returns [`Error::Database`] or [`Error::Io`] if loading nodes or vectors fails.
pub fn tree_traversal_search(
    query_vec: &[f32],
    store: &Store,
    doc_id: DocId,
    top_k: usize,
    alpha: f32,
) -> Result<Vec<SearchResult>> {
    let all_vecs = store.load_all_vectors()?;
    tree_traversal_search_with_vectors(query_vec, store, &all_vecs, doc_id, top_k, alpha)
}

/// Like [`tree_traversal_search`], but reuses a pre-loaded `all_vecs` buffer to avoid
/// re-reading `vectors.bin` when traversing multiple documents.
///
/// # Errors
///
/// Returns [`Error::Database`] if querying SQLite nodes or document path fails.
pub fn tree_traversal_search_with_vectors(
    query_vec: &[f32],
    store: &Store,
    all_vecs: &[f32],
    doc_id: DocId,
    top_k: usize,
    alpha: f32,
) -> Result<Vec<SearchResult>> {
    let dim = store.vector_dim();
    let nodes = store.get_tree(doc_id)?;

    if nodes.is_empty() {
        return Ok(Vec::new());
    }

    let Some(doc_path) = store.get_document_path(doc_id)? else {
        return Ok(Vec::new());
    };

    let query_norm = l2_norm(query_vec);
    let max_level = nodes.iter().map(|n| n.level).max().unwrap_or(0);

    // Group node indices by level once rather than scanning all nodes per level.
    let mut by_level: HashMap<i64, Vec<&NodeRecord>> = HashMap::new();
    for node in &nodes {
        by_level.entry(node.level).or_default().push(node);
    }

    let mut path_scores: HashMap<NodeId, f32> = HashMap::with_capacity(nodes.len());

    for current_level in (0..=max_level).rev() {
        let Some(level_nodes) = by_level.get(&current_level) else {
            continue;
        };

        for &node in level_nodes {
            let Some(offset_raw) = node.vector_offset else {
                continue;
            };
            let Ok(offset) = usize::try_from(offset_raw) else {
                continue;
            };
            let Ok(node_vec) = Store::vector_slice_from(all_vecs, offset, dim) else {
                continue;
            };

            let cosine = if query_norm < 1e-10 || query_vec.len() != node_vec.len() {
                0.0
            } else {
                cosine_with_precomputed_norm(query_vec, query_norm, node_vec)
            };

            let parent_score = node
                .parent_id
                .and_then(|pid| path_scores.get(&pid).copied())
                .unwrap_or(cosine);

            let path_score = if node.parent_id.is_none() || current_level == max_level {
                cosine
            } else {
                alpha * parent_score + (1.0 - alpha) * cosine
            };

            path_scores.insert(node.id, path_score);
        }
    }

    let mut candidates: Vec<(&NodeRecord, f32)> = nodes
        .iter()
        .filter(|n| n.level == 0)
        .filter_map(|n| path_scores.get(&n.id).map(|&s| (n, s)))
        .collect();

    if candidates.is_empty() {
        candidates = nodes
            .iter()
            .filter_map(|n| path_scores.get(&n.id).map(|&s| (n, s)))
            .collect();
    }

    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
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

/// Collapsed-tree brute-force cosine similarity search over a flat vector array.
pub struct CollapsedSearch;

impl CollapsedSearch {
    /// Computes cosine similarity between two equal-length vectors (returns `0.0` on mismatch
    /// or zero-norm vectors).
    pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        cosine_similarity(a, b)
    }

    /// Searches `all_vectors` (flat `[n_vectors * dim]`) for the `top_k` most similar vectors
    /// to `query_vec`, returning `(vector_index, cosine_similarity)` sorted descending.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidVectorData`] if `query_vec.len() != dim` when `dim > 0` and
    /// `all_vectors` is non-empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use docindex::CollapsedSearch;
    ///
    /// let all = vec![1.0_f32, 0.0, 0.0, 1.0];
    /// let hits = CollapsedSearch::search(&[1.0, 0.0], &all, 2, 1).unwrap();
    /// assert_eq!(hits[0].0, 0);
    /// ```
    pub fn search(
        query_vec: &[f32],
        all_vectors: &[f32],
        dim: usize,
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        if all_vectors.is_empty() || dim == 0 || top_k == 0 {
            return Ok(Vec::new());
        }
        if query_vec.len() != dim {
            return Err(Error::InvalidVectorData(format!(
                "query dimension {} does not match index dimension {dim}",
                query_vec.len()
            )));
        }

        let query_norm = l2_norm(query_vec);
        let mut scores: Vec<(usize, f32)> = all_vectors
            .chunks_exact(dim)
            .enumerate()
            .map(|(i, v)| {
                let score = if query_norm < 1e-10 {
                    0.0
                } else {
                    cosine_with_precomputed_norm(query_vec, query_norm, v)
                };
                (i, score)
            })
            .collect();

        if top_k < scores.len() {
            scores.select_nth_unstable_by(top_k, |a, b| b.1.total_cmp(&a.1));
            scores.truncate(top_k);
        }
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(scores)
    }
}
