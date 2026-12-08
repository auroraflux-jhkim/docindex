//! High-level synchronous orchestration API shared by CLI, HTTP, and MCP frontends.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::embed::provider::{EmbedProvider, OrtProvider};
use crate::error::{Error, Result};
use crate::index::CollapsedSearch;
use crate::index::search::{SearchResult, SearchStrategy, tree_traversal_search_with_vectors};
use crate::ingest::IngestPipeline;
use crate::store::{DocumentMeta, NodeRecord, Store};
use crate::types::{DEFAULT_VECTOR_DIM, DocId, NodeId, SourceType};

/// Standard Reciprocal Rank Fusion constant (`k = 60`, Cormack et al., SIGIR 2009).
pub const RRF_K: f32 = 60.0;

/// Maximum file size (in bytes) included during recursive `bulk` indexing.
const MAX_BULK_FILE_BYTES: u64 = 512_000;

/// Default EMA blending weight for tree-traversal search.
const TREE_TRAVERSAL_ALPHA: f32 = 0.5;

/// Directories skipped during recursive `bulk` indexing.
const IGNORED_DIRS: &[&str] = &[
    "node_modules",
    "target",
    "vendor",
    "__pycache__",
    "test-results",
];

/// Summary returned after indexing a single document file.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexResult {
    /// Assigned SQLite document ID.
    pub doc_id: DocId,
    /// Document title derived from the root heading or filename stem.
    pub title: Option<String>,
    /// Detected input format (`markdown` or `pdf`).
    pub source_type: SourceType,
    /// Total number of nodes stored for the document.
    pub nodes: i64,
}

/// Summary returned after synchronizing a directory.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncResult {
    /// Number of newly indexed or updated files.
    pub synced: usize,
    /// Number of stale documents removed from the index.
    pub deleted: usize,
    /// Number of unmodified files skipped.
    pub unchanged: usize,
}

/// Preview returned by [`sync_dir_dry_run`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncDryRunResult {
    /// Paths that would be indexed or re-indexed.
    pub would_add: Vec<String>,
    /// Stored document paths that would be deleted.
    pub would_remove: Vec<String>,
    /// Count of paths in `would_add`.
    pub total_add: usize,
    /// Count of paths in `would_remove`.
    pub total_remove: usize,
}

/// Database statistics returned by [`get_info`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InfoResult {
    /// Total indexed documents.
    pub documents: i64,
    /// Total indexed nodes across all documents.
    pub nodes: i64,
    /// Total stored embedding vectors.
    pub vectors: usize,
    /// Display path to the data directory.
    pub db_dir: String,
}

/// Summary returned after recursive bulk indexing.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BulkIndexResult {
    /// Total candidate files discovered.
    pub total: usize,
    /// Files indexed successfully.
    pub success: usize,
    /// Files that failed to parse or index.
    pub fail: usize,
    /// Unmodified files skipped.
    pub skip: usize,
}

/// Preview returned by [`bulk_index_dry_run`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BulkDryRunResult {
    /// Paths that would be indexed or re-indexed.
    pub would_add: Vec<String>,
    /// Unmodified paths that would be skipped.
    pub would_skip: Vec<String>,
    /// Count of paths in `would_add`.
    pub total_add: usize,
    /// Count of paths in `would_skip`.
    pub total_skip: usize,
}

/// Resolves the ONNX model directory, falling back to `~/.docindex/models/nomic-embed-text-v1.5`.
pub fn resolve_model_dir(model: Option<&Path>) -> PathBuf {
    model.map_or_else(
        || dirs_home().join(".docindex/models/nomic-embed-text-v1.5"),
        Path::to_path_buf,
    )
}

/// Searches the index using hybrid RRF (vector + FTS5 BM25) when vectors and an ONNX model
/// are available, or falls back to SQLite FTS5 BM25 search otherwise.
///
/// # Errors
///
/// Returns [`Error::Database`], [`Error::Io`], [`Error::Embed`], or [`Error::InvalidVectorData`]
/// if opening the store, loading vectors, or embedding the query fails.
pub fn search_query(
    db_dir: &Path,
    model_dir: &Path,
    query: &str,
    top_k: usize,
    strategy: SearchStrategy,
) -> Result<Vec<SearchResult>> {
    let store = Store::open(db_dir)?;
    let all_vecs = store.load_all_vectors()?;
    let dim = store.vector_dim();

    if !all_vecs.is_empty() && OrtProvider::model_exists(model_dir) {
        let mut provider = OrtProvider::new(model_dir)?;
        let query_vecs = provider.embed(&[query])?;
        let Some(query_vec) = query_vecs.first() else {
            return Ok(Vec::new());
        };

        let vec_results = search_vector(&store, query_vec, &all_vecs, dim, top_k, strategy)?;
        let fts_limit = top_k.saturating_mul(2);
        let fts_results = store.search_fts(query, fts_limit).unwrap_or_default();

        let vec_ids: Vec<NodeId> = vec_results.iter().map(|r| r.node_id).collect();
        let fts_ids: Vec<NodeId> = fts_results.iter().map(|&(id, _)| id).collect();
        let fused = fuse_rrf(&vec_ids, &fts_ids, top_k);

        let mut vec_by_id: HashMap<NodeId, SearchResult> =
            vec_results.into_iter().map(|r| (r.node_id, r)).collect();

        let results = fused
            .into_iter()
            .filter_map(|(nid, rrf_score)| {
                if let Some(mut sr) = vec_by_id.remove(&nid) {
                    sr.score = rrf_score;
                    Some(sr)
                } else {
                    load_search_result(&store, nid, rrf_score)
                }
            })
            .collect();

        Ok(results)
    } else {
        Ok(search_fts_only(&store, query, top_k))
    }
}

/// Fuses two ranked node-ID lists via Reciprocal Rank Fusion (`k = 60`).
///
/// Nodes appearing in only one list receive a fallback rank of `top_k * 2 + 1`.
/// Returns at most `top_k` `(node_id, rrf_score)` pairs sorted descending by score.
///
/// # Examples
///
/// ```
/// use docindex::api::fuse_rrf;
/// use docindex::NodeId;
///
/// let a = NodeId::new(1);
/// let b = NodeId::new(2);
/// let c = NodeId::new(3);
/// let fused = fuse_rrf(&[a, b], &[b, a, c], 2);
/// assert_eq!(fused.len(), 2);
/// assert!(fused[0].1 >= fused[1].1);
/// ```
#[allow(clippy::cast_precision_loss)]
pub fn fuse_rrf(vec_ranked: &[NodeId], fts_ranked: &[NodeId], top_k: usize) -> Vec<(NodeId, f32)> {
    if top_k == 0 {
        return Vec::new();
    }

    let fallback_rank = (top_k.saturating_mul(2) + 1) as f32;

    let vec_rank: HashMap<NodeId, f32> = vec_ranked
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, (i + 1) as f32))
        .collect();
    let fts_rank: HashMap<NodeId, f32> = fts_ranked
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, (i + 1) as f32))
        .collect();

    let mut all_ids: Vec<NodeId> = Vec::with_capacity(vec_ranked.len() + fts_ranked.len());
    all_ids.extend_from_slice(vec_ranked);
    for &id in fts_ranked {
        if !vec_rank.contains_key(&id) {
            all_ids.push(id);
        }
    }

    let mut scored: Vec<(NodeId, f32)> = all_ids
        .into_iter()
        .map(|nid| {
            let rv = vec_rank.get(&nid).copied().unwrap_or(fallback_rank);
            let rf = fts_rank.get(&nid).copied().unwrap_or(fallback_rank);
            let rrf = 1.0 / (RRF_K + rv) + 1.0 / (RRF_K + rf);
            (nid, rrf)
        })
        .collect();

    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k);
    scored
}

fn search_vector(
    store: &Store,
    query_vec: &[f32],
    all_vecs: &[f32],
    dim: usize,
    top_k: usize,
    strategy: SearchStrategy,
) -> Result<Vec<SearchResult>> {
    match strategy {
        SearchStrategy::Collapsed => {
            let hits = CollapsedSearch::search(query_vec, all_vecs, dim, top_k)?;
            let mut results = Vec::with_capacity(hits.len());
            for (idx, score) in hits {
                let Ok(offset) = i64::try_from(idx) else {
                    continue;
                };
                if let Ok(Some(node)) = store.get_node_by_vector_offset(offset)
                    && let Ok(Some(doc_path)) = store.get_document_path(node.doc_id)
                {
                    results.push(SearchResult {
                        doc_id: node.doc_id,
                        node_id: node.id,
                        content: node.content,
                        path: doc_path,
                        title: node.title,
                        score,
                    });
                }
            }
            Ok(results)
        }
        SearchStrategy::Tree => {
            let all_docs = store.get_all_documents()?;
            let mut all_results: Vec<SearchResult> = Vec::new();
            for (doc_id, _) in all_docs {
                let mut results = tree_traversal_search_with_vectors(
                    query_vec,
                    store,
                    all_vecs,
                    doc_id,
                    top_k,
                    TREE_TRAVERSAL_ALPHA,
                )?;
                all_results.append(&mut results);
            }
            all_results.sort_by(|a, b| b.score.total_cmp(&a.score));
            all_results.truncate(top_k);
            Ok(all_results)
        }
    }
}

fn search_fts_only(store: &Store, query: &str, top_k: usize) -> Vec<SearchResult> {
    let fts_results = store.search_fts(query, top_k).unwrap_or_default();
    fts_results
        .into_iter()
        .take(top_k)
        .filter_map(|(node_id, bm25_score)| load_search_result(store, node_id, bm25_score))
        .collect()
}

fn load_search_result(store: &Store, node_id: NodeId, relevance: f32) -> Option<SearchResult> {
    let node = store.get_node_by_id(node_id).ok()??;
    let doc_path = store.get_document_path(node.doc_id).ok()??;
    Some(SearchResult {
        doc_id: node.doc_id,
        node_id: node.id,
        content: node.content,
        path: doc_path,
        title: node.title,
        score: relevance,
    })
}

/// Indexes a single Markdown or PDF file into `db_dir`.
///
/// # Errors
///
/// Returns errors from opening the store, parsing the file, or saving to SQLite/vector storage.
pub fn index_file(path: &Path, db_dir: &Path, model_dir: &Path) -> Result<IndexResult> {
    let mut store = Store::open(db_dir)?;
    index_file_with_store(path, model_dir, &mut store)
}

/// Synchronizes top-level supported files in `dir` with `db_dir` (non-recursive).
///
/// Indexes new or modified files (comparing Unix mtime) and removes documents whose files
/// are no longer present in `dir`. Loads the ONNX embedding model at most once.
///
/// # Errors
///
/// Returns errors from reading `dir`, accessing the store, or indexing files.
pub fn sync_dir(dir: &Path, db_dir: &Path, model_dir: &Path) -> Result<SyncResult> {
    let mut store = Store::open(db_dir)?;
    let plan = build_sync_plan(dir, &store)?;

    let mut deleted = 0usize;
    for (doc_id, _) in &plan.to_remove {
        store.delete_document(*doc_id)?;
        deleted += 1;
    }

    let mut synced = 0usize;
    if !plan.to_sync.is_empty() {
        let mut provider = OrtProvider::new(model_dir).ok();
        for (path_str, existing_doc_id) in &plan.to_sync {
            if let Some(doc_id) = existing_doc_id {
                store.delete_document(*doc_id)?;
            }
            index_file_with_provider(Path::new(path_str), provider.as_mut(), &mut store)?;
            synced += 1;
        }
    }

    Ok(SyncResult {
        synced,
        deleted,
        unchanged: plan.unchanged,
    })
}

/// Computes what [`sync_dir`] would add/update or remove without modifying the database.
///
/// # Errors
///
/// Returns errors from reading `dir` or querying the store.
pub fn sync_dir_dry_run(dir: &Path, db_dir: &Path) -> Result<SyncDryRunResult> {
    let store = Store::open(db_dir)?;
    let plan = build_sync_plan(dir, &store)?;

    let would_add: Vec<String> = plan.to_sync.into_iter().map(|(p, _)| p).collect();
    let would_remove: Vec<String> = plan.to_remove.into_iter().map(|(_, p)| p).collect();
    let total_add = would_add.len();
    let total_remove = would_remove.len();

    Ok(SyncDryRunResult {
        would_add,
        would_remove,
        total_add,
        total_remove,
    })
}

struct SyncPlan {
    to_sync: Vec<(String, Option<DocId>)>,
    to_remove: Vec<(DocId, String)>,
    unchanged: usize,
}

fn build_sync_plan(dir: &Path, store: &Store) -> Result<SyncPlan> {
    let mut disk_files: HashMap<String, i64> = HashMap::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if SourceType::from_path(&path).is_none() {
            continue;
        }
        let path_str = path.to_string_lossy().into_owned();
        let mtime = file_mtime_unix(&path);
        disk_files.insert(path_str, mtime);
    }

    // Single query fetches all stored docs and mtimes, avoiding N+1 lookups.
    let stored_docs = store.get_all_documents_with_mtime()?;
    let mut stored_by_path: HashMap<String, (DocId, i64)> =
        HashMap::with_capacity(stored_docs.len());
    let mut to_remove = Vec::new();

    for doc in stored_docs {
        if disk_files.contains_key(&doc.path) {
            stored_by_path.insert(doc.path, (doc.id, doc.file_mtime));
        } else {
            to_remove.push((doc.id, doc.path));
        }
    }

    let mut to_sync = Vec::new();
    let mut unchanged = 0usize;

    for (path_str, disk_mtime) in disk_files {
        match stored_by_path.get(&path_str) {
            None => to_sync.push((path_str, None)),
            Some(&(doc_id, stored_mtime)) if disk_mtime > stored_mtime => {
                to_sync.push((path_str, Some(doc_id)));
            }
            Some(_) => unchanged += 1,
        }
    }

    Ok(SyncPlan {
        to_sync,
        to_remove,
        unchanged,
    })
}

/// Returns document, node, and vector statistics for the index at `db_dir`.
///
/// # Errors
///
/// Returns errors from opening the store or querying SQLite counts.
pub fn get_info(db_dir: &Path) -> Result<InfoResult> {
    let store = Store::open(db_dir)?;
    Ok(InfoResult {
        documents: store.doc_count()?,
        nodes: store.node_count()?,
        vectors: store.vector_count(),
        db_dir: db_dir.display().to_string(),
    })
}

/// Exports the hierarchical JSON tree for `doc_id`.
///
/// # Errors
///
/// Returns [`Error::NotFound`] if `doc_id` has no nodes in `db_dir`, or [`Error::Database`]
/// on SQLite failure.
pub fn export_tree(doc_id: DocId, db_dir: &Path) -> Result<serde_json::Value> {
    let store = Store::open(db_dir)?;
    let nodes = store.get_tree(doc_id)?;

    if nodes.is_empty() {
        return Err(Error::NotFound(format!(
            "document not found: doc_id={doc_id}"
        )));
    }

    Ok(build_tree_json(&nodes, usize::MAX))
}

/// Recursively bulk-indexes supported files under `dirs`, loading the embedding model once.
///
/// Skips hidden directories, common build/dependency directories, and files larger than 512 KB.
///
/// # Errors
///
/// Returns errors from opening the store or reading existing document metadata.
pub fn bulk_index(
    dirs: &[&Path],
    db_dir: &Path,
    model_dir: &Path,
    on_progress: impl Fn(usize, usize, &Path),
) -> Result<BulkIndexResult> {
    let mut store = Store::open(db_dir)?;
    let files = collect_all_target_files(dirs);
    let total = files.len();

    let mut stored_by_path: HashMap<String, (DocId, i64)> = store
        .get_all_documents_with_mtime()?
        .into_iter()
        .map(|d| (d.path, (d.id, d.file_mtime)))
        .collect();

    let mut provider = OrtProvider::new(model_dir).ok();
    let mut success = 0usize;
    let mut fail = 0usize;
    let mut skip = 0usize;

    for (i, path) in files.iter().enumerate() {
        on_progress(i + 1, total, path);

        let path_str = path.to_string_lossy().into_owned();
        let disk_mtime = file_mtime_unix(path);

        if let Some(&(doc_id, stored_mtime)) = stored_by_path.get(&path_str) {
            if disk_mtime <= stored_mtime {
                skip += 1;
                continue;
            }
            let _ = store.delete_document(doc_id);
        }

        match index_file_with_provider(path, provider.as_mut(), &mut store) {
            Ok(res) => {
                stored_by_path.insert(path_str, (res.doc_id, disk_mtime));
                success += 1;
            }
            Err(e) => {
                eprintln!("fail: {}: {e}", path.display());
                fail += 1;
            }
        }
    }

    Ok(BulkIndexResult {
        total,
        success,
        fail,
        skip,
    })
}

/// Computes which files [`bulk_index`] would add or skip without modifying the database.
///
/// # Errors
///
/// Returns errors from opening the store or reading existing document metadata.
pub fn bulk_index_dry_run(dirs: &[&Path], db_dir: &Path) -> Result<BulkDryRunResult> {
    let store = Store::open(db_dir)?;
    let files = collect_all_target_files(dirs);

    let stored_by_path: HashMap<String, i64> = store
        .get_all_documents_with_mtime()?
        .into_iter()
        .map(|d| (d.path, d.file_mtime))
        .collect();

    let mut would_add = Vec::new();
    let mut would_skip = Vec::new();

    for path in &files {
        let path_str = path.to_string_lossy().into_owned();
        let disk_mtime = file_mtime_unix(path);
        match stored_by_path.get(&path_str) {
            Some(&stored_mtime) if disk_mtime <= stored_mtime => would_skip.push(path_str),
            _ => would_add.push(path_str),
        }
    }

    let total_add = would_add.len();
    let total_skip = would_skip.len();

    Ok(BulkDryRunResult {
        would_add,
        would_skip,
        total_add,
        total_skip,
    })
}

fn collect_all_target_files(dirs: &[&Path]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for dir in dirs {
        collect_files_recursive(dir, &mut files);
    }
    files
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') || IGNORED_DIRS.contains(&name) {
            continue;
        }
        if path.is_dir() {
            collect_files_recursive(&path, out);
        } else if SourceType::from_path(&path).is_some()
            && path
                .metadata()
                .is_ok_and(|m| m.len() > 0 && m.len() < MAX_BULK_FILE_BYTES)
        {
            out.push(path);
        }
    }
}

// --- Internal helpers ---

/// Indexes a single file with an optional pre-loaded embedding provider (avoids model reload).
#[allow(clippy::cast_possible_wrap)]
pub(crate) fn index_file_with_provider(
    path: &Path,
    provider: Option<&mut OrtProvider>,
    store: &mut Store,
) -> Result<IndexResult> {
    let tree = IngestPipeline::ingest_file(path)?;

    let title = tree
        .root()
        .and_then(|r| r.title.clone())
        .or_else(|| path.file_stem().and_then(|s| s.to_str()).map(String::from));

    let node_count = i64::try_from(tree.nodes.len()).unwrap_or(i64::MAX);
    let file_mtime = file_mtime_unix(path);

    let doc_meta = DocumentMeta::new(
        path.to_string_lossy().into_owned(),
        title.clone(),
        tree.source_type,
        node_count,
        file_mtime,
    );

    let doc_id = store.save_document(&doc_meta)?;
    let mut records = tree.to_node_records(doc_id, DEFAULT_VECTOR_DIM);

    if let Some(provider) = provider {
        let text_refs: Vec<&str> = tree.nodes.iter().map(|n| n.content.as_str()).collect();
        match provider.embed(&text_refs) {
            Ok(vectors) => {
                let offset_start = store.append_vectors(&vectors)?;
                for (i, record) in records.iter_mut().enumerate() {
                    record.vector_offset = i64::try_from(offset_start + i).ok();
                }
            }
            Err(e) => eprintln!("warn: embed failed: {e}"),
        }
    }

    store.save_nodes(doc_id, &records)?;
    Ok(IndexResult {
        doc_id,
        title,
        source_type: tree.source_type,
        nodes: node_count,
    })
}

pub(crate) fn index_file_with_store(
    path: &Path,
    model_dir: &Path,
    store: &mut Store,
) -> Result<IndexResult> {
    let mut provider = OrtProvider::new(model_dir).ok();
    index_file_with_provider(path, provider.as_mut(), store)
}

#[allow(clippy::cast_possible_wrap)]
pub(crate) fn file_mtime_unix(path: &Path) -> i64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .map_or(0, |t| {
            t.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64
        })
}

/// Builds a hierarchical JSON array from flat `nodes` in `O(N)` time, stopping at `max_depth`.
pub(crate) fn build_tree_json(nodes: &[NodeRecord], max_depth: usize) -> serde_json::Value {
    let mut children_map: HashMap<Option<NodeId>, Vec<&NodeRecord>> =
        HashMap::with_capacity(nodes.len());
    for node in nodes {
        children_map.entry(node.parent_id).or_default().push(node);
    }
    build_tree_json_recursive(&children_map, None, max_depth, 0)
}

fn build_tree_json_recursive(
    children_map: &HashMap<Option<NodeId>, Vec<&NodeRecord>>,
    parent_id: Option<NodeId>,
    max_depth: usize,
    current_depth: usize,
) -> serde_json::Value {
    if current_depth > max_depth {
        return json!([]);
    }

    let Some(children) = children_map.get(&parent_id) else {
        return json!([]);
    };

    let entries: Vec<serde_json::Value> = children
        .iter()
        .map(|n| {
            let sub =
                build_tree_json_recursive(children_map, Some(n.id), max_depth, current_depth + 1);
            json!({
                "node_id": n.id,
                "title": n.title,
                "level": n.level,
                "node_type": n.node_type,
                "content": n.content,
                "children": sub,
            })
        })
        .collect();

    json!(entries)
}

pub(crate) fn dirs_home() -> PathBuf {
    std::env::var("HOME").map_or_else(|_| PathBuf::from("."), PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NodeType;

    #[test]
    fn fuse_rrf_prioritizes_consensus_over_single_signal() {
        let a = NodeId::new(1);
        let b = NodeId::new(2);
        let c = NodeId::new(3);
        let d = NodeId::new(4);

        // `a` is #1 in both; `d` is mid-ranked in both; `c` is #1 in FTS only.
        let fused = fuse_rrf(&[a, b, d], &[c, a, d], 4);
        assert_eq!(fused[0].0, a);
        let pos_d = fused.iter().position(|&(id, _)| id == d).unwrap();
        let pos_c = fused.iter().position(|&(id, _)| id == c).unwrap();
        assert!(
            pos_d < pos_c,
            "consensus node d should outrank single-signal c"
        );
    }

    #[test]
    fn fuse_rrf_zero_top_k_returns_empty() {
        assert!(fuse_rrf(&[NodeId::new(1)], &[NodeId::new(1)], 0).is_empty());
    }

    #[test]
    fn build_tree_json_respects_max_depth() {
        let doc_id = DocId::new(1);
        let nodes = vec![
            NodeRecord::new(
                NodeId::new(1),
                doc_id,
                None,
                0,
                NodeType::Root,
                Some("Root".into()),
                "r",
            ),
            NodeRecord::new(
                NodeId::new(2),
                doc_id,
                Some(NodeId::new(1)),
                1,
                NodeType::Section,
                Some("S1".into()),
                "s1",
            ),
            NodeRecord::new(
                NodeId::new(3),
                doc_id,
                Some(NodeId::new(2)),
                2,
                NodeType::Section,
                Some("S2".into()),
                "s2",
            ),
        ];

        let depth0 = build_tree_json(&nodes, 0);
        assert_eq!(depth0.as_array().unwrap().len(), 1);
        assert!(depth0[0]["children"].as_array().unwrap().is_empty());

        let depth_all = build_tree_json(&nodes, usize::MAX);
        assert_eq!(depth_all[0]["children"][0]["children"][0]["node_id"], 3);
    }
}
