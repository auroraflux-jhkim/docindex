//! Recursive RAPTOR cluster summary tree builder.

use super::gmm::{default_k, gmm_cluster};
use super::pca::pca_reduce;
use crate::embed::provider::{EmbedProvider, SummarizeProvider};
use crate::error::Result;
use crate::store::{NodeRecord, Store};
use crate::types::{DEFAULT_VECTOR_DIM, DocId, NodeId, NodeType};

/// Minimum number of nodes required to build another summary level.
const MIN_NODES_TO_CLUSTER: usize = 12;
/// Target PCA dimensionality before GMM clustering.
const PCA_TARGET_DIM: usize = 20;
/// Maximum GMM EM iterations per level.
const GMM_MAX_ITER: usize = 100;
/// Soft-membership responsibility threshold for including a node in a cluster summary.
const SOFT_MEMBERSHIP_THRESHOLD: f64 = 0.1;

/// Builds a recursive RAPTOR summary tree over leaf document chunks.
pub struct ClusterTree;

impl ClusterTree {
    /// Recursively clusters `leaf_records` using PCA + diagonal GMM, summarizes each cluster
    /// via `summarizer`, embeds the summaries via `embedder`, and persists them to `store`.
    ///
    /// Stops when the current level has 11 or fewer nodes.
    ///
    /// # Errors
    ///
    /// Returns errors from embedding, summarization, or SQLite/vector persistence.
    pub fn build(
        leaf_records: &[NodeRecord],
        embedder: &mut dyn EmbedProvider,
        summarizer: &dyn SummarizeProvider,
        store: &mut Store,
        doc_id: DocId,
    ) -> Result<Vec<NodeRecord>> {
        Self::build_recursive(leaf_records, embedder, summarizer, store, doc_id, 1)
    }

    #[allow(clippy::cast_possible_wrap)]
    fn build_recursive(
        nodes: &[NodeRecord],
        embedder: &mut dyn EmbedProvider,
        summarizer: &dyn SummarizeProvider,
        store: &mut Store,
        doc_id: DocId,
        depth: i64,
    ) -> Result<Vec<NodeRecord>> {
        if nodes.len() < MIN_NODES_TO_CLUSTER {
            return Ok(Vec::new());
        }

        let texts: Vec<&str> = nodes.iter().map(|n| n.content.as_str()).collect();
        let vectors = embedder.embed(&texts)?;

        let reduced = pca_reduce(&vectors, PCA_TARGET_DIM);
        let k = default_k(reduced.len());
        if k < 2 {
            return Ok(Vec::new());
        }
        let gmm_result = gmm_cluster(&reduced, k, GMM_MAX_ITER);

        let max_leaf_level = nodes.iter().map(|n| n.level).max().unwrap_or(1);
        let summary_level = max_leaf_level + 1;
        let dim = i64::try_from(embedder.dim()).unwrap_or(DEFAULT_VECTOR_DIM as i64);

        let mut summary_records = Vec::new();
        for cluster_id in 0..gmm_result.n_clusters {
            let mut weighted_nodes: Vec<(f64, &str)> = gmm_result
                .responsibilities
                .iter()
                .enumerate()
                .filter_map(|(i, row)| {
                    let w = row.get(cluster_id).copied().unwrap_or(0.0);
                    (w >= SOFT_MEMBERSHIP_THRESHOLD).then_some((w, nodes[i].content.as_str()))
                })
                .collect();

            weighted_nodes.sort_by(|a, b| b.0.total_cmp(&a.0));

            if weighted_nodes.is_empty() {
                continue;
            }

            let cluster_texts: Vec<&str> = weighted_nodes.iter().map(|&(_, t)| t).collect();
            let summary_text = summarizer.summarize(&cluster_texts)?;
            let summary_vecs = embedder.embed(&[summary_text.as_str()])?;
            let vec_offset = store.append_vectors(&summary_vecs)?;

            let mut record = NodeRecord::new(
                NodeId::new(0),
                doc_id,
                None,
                summary_level,
                NodeType::Summary,
                Some(format!("Summary L{depth} C{cluster_id}")),
                summary_text,
            );
            record.vector_offset = i64::try_from(vec_offset).ok();
            record.vector_dim = dim;
            summary_records.push(record);
        }

        if !summary_records.is_empty() {
            store.save_summary_nodes(doc_id, &summary_records)?;
        }

        if summary_records.len() >= MIN_NODES_TO_CLUSTER {
            let more = Self::build_recursive(
                &summary_records,
                embedder,
                summarizer,
                store,
                doc_id,
                depth + 1,
            )?;
            summary_records.extend(more);
        }

        Ok(summary_records)
    }
}
