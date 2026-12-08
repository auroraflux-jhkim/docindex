use super::gmm::{default_k, gmm_cluster};
use super::pca::pca_reduce;
use crate::embed::provider::{EmbedProvider, SummarizeProvider};
use crate::store::{NodeRecord, Store};
use anyhow::Result;

pub struct ClusterTree;

impl ClusterTree {
    pub fn build(
        leaf_records: &[NodeRecord],
        embedder: &mut dyn EmbedProvider,
        summarizer: &dyn SummarizeProvider,
        store: &mut Store,
        doc_id: i64,
    ) -> Result<Vec<NodeRecord>> {
        Self::build_recursive(leaf_records, embedder, summarizer, store, doc_id, 1)
    }

    fn build_recursive(
        nodes: &[NodeRecord],
        embedder: &mut dyn EmbedProvider,
        summarizer: &dyn SummarizeProvider,
        store: &mut Store,
        doc_id: i64,
        depth: i64,
    ) -> Result<Vec<NodeRecord>> {
        if nodes.len() <= 11 {
            return Ok(vec![]);
        }

        let texts: Vec<&str> = nodes.iter().map(|n| n.content.as_str()).collect();
        let vectors = embedder.embed(&texts)?;

        let reduced = pca_reduce(&vectors, 20);

        let k = default_k(reduced.len());
        if k < 2 {
            return Ok(vec![]);
        }
        let gmm_result = gmm_cluster(&reduced, k, 100);

        const SOFT_THRESHOLD: f64 = 0.1;

        let mut summary_records = Vec::new();
        for cluster_id in 0..gmm_result.n_clusters {
            let mut weighted_nodes: Vec<(f64, &str)> = gmm_result
                .responsibilities
                .iter()
                .enumerate()
                .filter_map(|(i, row)| {
                    let w = row.get(cluster_id).copied().unwrap_or(0.0);
                    if w >= SOFT_THRESHOLD {
                        Some((w, nodes[i].content.as_str()))
                    } else {
                        None
                    }
                })
                .collect();

            // Highest responsibility first
            weighted_nodes
                .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

            let cluster_texts: Vec<&str> = weighted_nodes.iter().map(|(_, t)| *t).collect();

            if cluster_texts.is_empty() {
                continue;
            }

            let summary_text = summarizer.summarize(&cluster_texts)?;

            let summary_vecs = embedder.embed(&[&summary_text])?;
            let vec_offset = store.append_vectors(&summary_vecs)?;

            // Parent level is max child level + 1 (adding depth directly would inflate levels during recursion)
            let max_leaf_level = nodes.iter().map(|n| n.level).max().unwrap_or(1);
            let summary_level = max_leaf_level + 1;

            summary_records.push(NodeRecord {
                id: 0,
                doc_id,
                parent_id: None,
                level: summary_level,
                node_type: "summary".to_string(),
                title: Some(format!("Summary L{} C{}", depth, cluster_id)),
                content: summary_text,
                start_offset: 0,
                end_offset: 0,
                vector_offset: Some(vec_offset as i64),
                vector_dim: 768,
            });
        }

        if !summary_records.is_empty() {
            store.save_summary_nodes(doc_id, &summary_records)?;
        }

        if summary_records.len() > 11 {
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
