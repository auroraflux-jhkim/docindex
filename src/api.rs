use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::path::Path;
use std::time::UNIX_EPOCH;

use crate::embed::provider::{EmbedProvider, OrtProvider};
use crate::index::search::{tree_traversal_search, SearchResult, SearchStrategy};
use crate::index::CollapsedSearch;
use crate::ingest::IngestPipeline;
use crate::store::{DocumentMeta, NodeRecord, Store};

const RRF_K: f32 = 60.0;

#[derive(Debug, Serialize, Deserialize)]
pub struct IndexResult {
    pub doc_id: i64,
    pub title: Option<String>,
    pub source_type: String,
    pub nodes: i64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SyncResult {
    pub synced: usize,
    pub deleted: usize,
    pub unchanged: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SyncDryRunResult {
    pub would_add: Vec<String>,
    pub would_remove: Vec<String>,
    pub total_add: usize,
    pub total_remove: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct InfoResult {
    pub documents: i64,
    pub nodes: i64,
    pub vectors: usize,
    pub db_dir: String,
}

pub fn resolve_model_dir(model: Option<&Path>) -> std::path::PathBuf {
    model
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| dirs_home().join(".docindex/models/nomic-embed-text-v1.5"))
}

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

    let has_model =
        model_dir.join("onnx/model.onnx").exists() || model_dir.join("model.onnx").exists();

    if !all_vecs.is_empty() && has_model {
        let mut provider = OrtProvider::new(model_dir)?;
        let query_vecs = provider.embed(&[query])?;
        let query_vec = &query_vecs[0];

        let vec_results: Vec<SearchResult> = match strategy {
            SearchStrategy::Collapsed => {
                let hits = CollapsedSearch::search(query_vec, &all_vecs, dim, top_k)?;
                hits.iter()
                    .filter_map(|&(idx, score)| {
                        let node = store.get_node_by_vector_offset(idx as i64).ok()??;
                        let doc_path = store.get_document_path(node.doc_id).ok()??;
                        Some(SearchResult {
                            doc_id: node.doc_id,
                            node_id: node.id,
                            content: node.content.clone(),
                            path: doc_path,
                            title: node.title.clone(),
                            score,
                        })
                    })
                    .collect()
            }
            SearchStrategy::Tree => {
                let doc_ids: Vec<i64> = {
                    let all_docs = store.get_all_documents()?;
                    all_docs.into_iter().map(|(id, _)| id).collect()
                };

                let mut all_results: Vec<SearchResult> = Vec::new();
                for doc_id in doc_ids {
                    let mut results = tree_traversal_search(query_vec, &store, doc_id, top_k, 0.5)?;
                    all_results.append(&mut results);
                }

                all_results.sort_by(|a, b| {
                    b.score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                all_results.truncate(top_k);
                all_results
            }
        };

        let fts_limit = top_k.saturating_mul(2);
        let fts_results = store.search_fts(query, fts_limit).unwrap_or_default();
        let fts_fallback_rank = (fts_limit + 1) as f32;

        let vec_rank: HashMap<i64, usize> = vec_results
            .iter()
            .enumerate()
            .map(|(i, r)| (r.node_id, i + 1))
            .collect();
        let fts_rank: HashMap<i64, usize> = fts_results
            .iter()
            .enumerate()
            .map(|(i, &(id, _))| (id, i + 1))
            .collect();

        let mut all_node_ids: Vec<i64> = vec_results.iter().map(|r| r.node_id).collect();
        for &(id, _) in &fts_results {
            if !vec_rank.contains_key(&id) {
                all_node_ids.push(id);
            }
        }

        let mut rrf_scores: Vec<(i64, f32)> = all_node_ids
            .iter()
            .map(|&nid| {
                let fallback = fts_fallback_rank;
                let rv = vec_rank
                    .get(&nid)
                    .copied()
                    .map(|r| r as f32)
                    .unwrap_or(fallback);
                let rf = fts_rank
                    .get(&nid)
                    .copied()
                    .map(|r| r as f32)
                    .unwrap_or(fallback);
                let rrf = 1.0 / (RRF_K + rv) + 1.0 / (RRF_K + rf);
                (nid, rrf)
            })
            .collect();

        rrf_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        rrf_scores.truncate(top_k);

        let vec_by_id: HashMap<i64, &SearchResult> =
            vec_results.iter().map(|r| (r.node_id, r)).collect();

        let results = rrf_scores
            .iter()
            .filter_map(|&(nid, rrf)| {
                if let Some(&sr) = vec_by_id.get(&nid) {
                    Some(SearchResult {
                        doc_id: sr.doc_id,
                        node_id: sr.node_id,
                        content: sr.content.clone(),
                        path: sr.path.clone(),
                        title: sr.title.clone(),
                        score: rrf,
                    })
                } else {
                    let node = store.get_node_by_id(nid).ok()??;
                    let doc_path = store.get_document_path(node.doc_id).ok()??;
                    Some(SearchResult {
                        doc_id: node.doc_id,
                        node_id: node.id,
                        content: node.content.clone(),
                        path: doc_path,
                        title: node.title.clone(),
                        score: rrf,
                    })
                }
            })
            .collect();

        Ok(results)
    } else {
        let fts_results = store.search_fts(query, top_k).unwrap_or_default();
        let results = fts_results
            .iter()
            .take(top_k)
            .filter_map(|&(node_id, bm25_score)| {
                let node = store.get_node_by_id(node_id).ok()??;
                let doc_path = store.get_document_path(node.doc_id).ok()??;
                Some(SearchResult {
                    doc_id: node.doc_id,
                    node_id: node.id,
                    content: node.content.clone(),
                    path: doc_path,
                    title: node.title.clone(),
                    score: bm25_score,
                })
            })
            .collect();
        Ok(results)
    }
}

pub fn index_file(path: &Path, db_dir: &Path, model_dir: &Path) -> Result<IndexResult> {
    let mut store = Store::open(db_dir)?;
    let (doc_id, title, source_type, node_count) =
        index_file_with_store(path, model_dir, &mut store)?;
    Ok(IndexResult {
        doc_id,
        title,
        source_type,
        nodes: node_count,
    })
}

pub fn sync_dir(dir: &Path, db_dir: &Path, model_dir: &Path) -> Result<SyncResult> {
    let mut store = Store::open(db_dir)?;

    let mut disk_files: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        if ext != "md" && ext != "markdown" && ext != "pdf" {
            continue;
        }
        let path_str = path.to_string_lossy().to_string();
        let mtime = file_mtime_unix(&path);
        disk_files.insert(path_str, mtime);
    }

    let db_docs = store.get_all_documents()?;
    let mut synced = 0usize;
    let mut deleted = 0usize;
    let mut unchanged = 0usize;

    for (doc_id, db_path) in &db_docs {
        if !disk_files.contains_key(db_path) {
            store.delete_document(*doc_id)?;
            deleted += 1;
        }
    }

    for (path_str, disk_mtime) in &disk_files {
        let path = Path::new(path_str);
        match store.get_document_by_path(path_str)? {
            None => {
                index_file_with_store(path, model_dir, &mut store)?;
                synced += 1;
            }
            Some((doc_id, stored_mtime)) => {
                if *disk_mtime > stored_mtime {
                    store.delete_document(doc_id)?;
                    index_file_with_store(path, model_dir, &mut store)?;
                    synced += 1;
                } else {
                    unchanged += 1;
                }
            }
        }
    }

    Ok(SyncResult {
        synced,
        deleted,
        unchanged,
    })
}

pub fn sync_dir_dry_run(dir: &Path, db_dir: &Path) -> Result<SyncDryRunResult> {
    let store = Store::open(db_dir)?;

    let mut disk_files: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        if ext != "md" && ext != "markdown" && ext != "pdf" {
            continue;
        }
        let path_str = path.to_string_lossy().to_string();
        let mtime = file_mtime_unix(&path);
        disk_files.insert(path_str, mtime);
    }

    let db_docs = store.get_all_documents()?;
    let mut would_add: Vec<String> = Vec::new();
    let mut would_remove: Vec<String> = Vec::new();

    for (_, db_path) in &db_docs {
        if !disk_files.contains_key(db_path) {
            would_remove.push(db_path.clone());
        }
    }

    for (path_str, disk_mtime) in &disk_files {
        match store.get_document_by_path(path_str)? {
            None => would_add.push(path_str.clone()),
            Some((_, stored_mtime)) => {
                if *disk_mtime > stored_mtime {
                    would_add.push(path_str.clone());
                }
            }
        }
    }

    let total_add = would_add.len();
    let total_remove = would_remove.len();
    Ok(SyncDryRunResult {
        would_add,
        would_remove,
        total_add,
        total_remove,
    })
}

pub fn get_info(db_dir: &Path) -> Result<InfoResult> {
    let store = Store::open(db_dir)?;

    Ok(InfoResult {
        documents: store.doc_count()?,
        nodes: store.node_count()?,
        vectors: store.vector_count(),
        db_dir: db_dir.display().to_string(),
    })
}

pub fn export_tree(doc_id: i64, db_dir: &Path) -> Result<serde_json::Value> {
    let store = Store::open(db_dir)?;
    let nodes = store.get_tree(doc_id)?;

    if nodes.is_empty() {
        bail!("document not found: doc_id={}", doc_id);
    }

    Ok(build_tree_json(&nodes, None, usize::MAX, 0))
}

/// Bulk-index files under `dirs` recursively. Model loaded once.
pub fn bulk_index(
    dirs: &[&Path],
    db_dir: &Path,
    model_dir: &Path,
    on_progress: impl Fn(usize, usize, &Path),
) -> Result<BulkIndexResult> {
    let mut store = Store::open(db_dir)?;

    // Collect all target files
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    for dir in dirs {
        collect_files_recursive(dir, &mut files);
    }
    let total = files.len();

    // Load model once
    let mut provider = OrtProvider::new(model_dir).ok();

    let mut success = 0usize;
    let mut fail = 0usize;
    let mut skip = 0usize;

    for (i, path) in files.iter().enumerate() {
        on_progress(i + 1, total, path);

        // Skip already-indexed (same mtime)
        let path_str = path.to_string_lossy().to_string();
        let disk_mtime = file_mtime_unix(path);
        if let Ok(Some((doc_id, stored_mtime))) = store.get_document_by_path(&path_str) {
            if disk_mtime <= stored_mtime {
                skip += 1;
                continue;
            }
            // Changed — re-index
            let _ = store.delete_document(doc_id);
        }

        match index_file_with_provider(path, provider.as_mut(), &mut store) {
            Ok(_) => success += 1,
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

#[derive(Debug, Serialize, Deserialize)]
pub struct BulkIndexResult {
    pub total: usize,
    pub success: usize,
    pub fail: usize,
    pub skip: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BulkDryRunResult {
    pub would_add: Vec<String>,
    pub would_skip: Vec<String>,
    pub total_add: usize,
    pub total_skip: usize,
}

pub fn bulk_index_dry_run(dirs: &[&Path], db_dir: &Path) -> Result<BulkDryRunResult> {
    let store = Store::open(db_dir)?;

    let mut files: Vec<std::path::PathBuf> = Vec::new();
    for dir in dirs {
        collect_files_recursive(dir, &mut files);
    }

    let mut would_add: Vec<String> = Vec::new();
    let mut would_skip: Vec<String> = Vec::new();

    for path in &files {
        let path_str = path.to_string_lossy().to_string();
        let disk_mtime = file_mtime_unix(path);
        match store.get_document_by_path(&path_str)? {
            Some((_, stored_mtime)) if disk_mtime <= stored_mtime => {
                would_skip.push(path_str);
            }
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

fn collect_files_recursive(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        // Skip hidden dirs, node_modules, target, .git, .venv, vendor
        if name.starts_with('.')
            || name == "node_modules"
            || name == "target"
            || name == "vendor"
            || name == "__pycache__"
            || name == "test-results"
        {
            continue;
        }
        if path.is_dir() {
            collect_files_recursive(&path, out);
        } else {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_lowercase();
            if (ext == "md" || ext == "markdown" || ext == "pdf")
                && path
                    .metadata()
                    .map(|m| m.len() > 0 && m.len() < 512_000)
                    .unwrap_or(false)
            {
                out.push(path);
            }
        }
    }
}

// --- Internal helpers ---

/// Index a single file with an optional pre-loaded provider (avoids model reload).
pub(crate) fn index_file_with_provider(
    path: &Path,
    provider: Option<&mut OrtProvider>,
    store: &mut Store,
) -> Result<(i64, Option<String>, String, i64)> {
    let tree = IngestPipeline::ingest_file(path)?;

    let title = tree.root().title.clone().or_else(|| {
        path.file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string())
    });

    let source_type = match tree.source_type {
        crate::ingest::SourceType::Markdown => "markdown",
        crate::ingest::SourceType::Pdf => "pdf",
    };

    let node_count = tree.nodes.len() as i64;
    let file_mtime = file_mtime_unix(path);

    let doc_meta = DocumentMeta {
        path: path.to_string_lossy().to_string(),
        title: title.clone(),
        source_type: source_type.to_string(),
        chunk_count: node_count,
        file_mtime,
    };

    let doc_id = store.save_document(&doc_meta)?;

    // Build O(N) reverse parent map
    let mut parent_of: Vec<Option<usize>> = vec![None; tree.nodes.len()];
    for (i, node) in tree.nodes.iter().enumerate() {
        for &child_idx in &node.children {
            if child_idx < parent_of.len() {
                parent_of[child_idx] = Some(i);
            }
        }
    }

    let mut records: Vec<NodeRecord> = tree
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let parent_id = parent_of[i];
            NodeRecord {
                id: i as i64,
                doc_id,
                parent_id: parent_id.map(|p| p as i64),
                level: n.level as i64,
                node_type: if n.level == 0 {
                    "root".to_string()
                } else {
                    "section".to_string()
                },
                title: n.title.clone(),
                content: n.content.clone(),
                start_offset: n.start_offset as i64,
                end_offset: n.end_offset as i64,
                vector_offset: None,
                vector_dim: 768,
            }
        })
        .collect();

    if let Some(provider) = provider {
        let texts: Vec<String> = tree.nodes.iter().map(|n| n.content.clone()).collect();
        let text_refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        match provider.embed(&text_refs) {
            Ok(vectors) => {
                let offset_start = store.append_vectors(&vectors)?;
                for (i, record) in records.iter_mut().enumerate() {
                    record.vector_offset = Some((offset_start + i) as i64);
                }
            }
            Err(e) => eprintln!("warn: embed failed: {e}"),
        }
    }

    store.save_nodes(doc_id, &records)?;
    Ok((doc_id, title, source_type.to_string(), node_count))
}

pub(crate) fn index_file_with_store(
    path: &Path,
    model_dir: &Path,
    store: &mut Store,
) -> Result<(i64, Option<String>, String, i64)> {
    let mut provider = OrtProvider::new(model_dir).ok();
    index_file_with_provider(path, provider.as_mut(), store)
}

pub(crate) fn file_mtime_unix(path: &Path) -> i64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .map(|t| t.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64)
        .unwrap_or(0)
}

pub(crate) fn build_tree_json(
    nodes: &[NodeRecord],
    parent_id: Option<i64>,
    max_depth: usize,
    current_depth: usize,
) -> serde_json::Value {
    if current_depth > max_depth {
        return json!([]);
    }

    let children: Vec<serde_json::Value> = nodes
        .iter()
        .filter(|n| n.parent_id == parent_id)
        .map(|n| {
            let mut obj = json!({
                "node_id": n.id,
                "title": n.title,
                "level": n.level,
                "node_type": n.node_type,
                "content": n.content,
            });
            let children = build_tree_json(nodes, Some(n.id), max_depth, current_depth + 1);
            obj["children"] = children;
            obj
        })
        .collect();

    json!(children)
}

pub(crate) fn dirs_home() -> std::path::PathBuf {
    std::env::var("HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from("."))
}
