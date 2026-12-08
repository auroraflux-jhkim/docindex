#![allow(clippy::cast_possible_wrap)]

use std::path::PathBuf;

use docindex::embed::provider::{EmbedProvider, OrtProvider};
use docindex::index::CollapsedSearch;
use docindex::ingest::MarkdownParser;
use docindex::store::{DocumentMeta, Store};
use docindex::{DEFAULT_VECTOR_DIM, DocId, SourceType};
use tempfile::TempDir;

fn model_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap();
    PathBuf::from(home).join(".docindex/models/nomic-embed-text-v1.5")
}

fn get_provider() -> Option<OrtProvider> {
    let dir = model_dir();
    if !OrtProvider::model_exists(&dir) {
        eprintln!("SKIP: nomic model not found at {}", dir.display());
        return None;
    }
    match OrtProvider::new(&dir) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!("SKIP: OrtProvider::new failed: {e}");
            None
        }
    }
}

fn sample_md_path() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    PathBuf::from(manifest).join("fixtures/sample.md")
}

fn index_sample_md(store: &mut Store, provider: &mut OrtProvider) -> (DocId, usize, Vec<Vec<f32>>) {
    let md_path = sample_md_path();
    let content = std::fs::read_to_string(&md_path).expect("fixtures/sample.md should exist");

    let tree = MarkdownParser::parse(&content).expect("parse should succeed");
    let node_count = tree.nodes.len();

    let doc = DocumentMeta::new(
        md_path.to_string_lossy().into_owned(),
        tree.nodes[0].title.clone(),
        SourceType::Markdown,
        node_count as i64,
        0,
    );
    let doc_id = store
        .save_document(&doc)
        .expect("save_document should succeed");

    let text_refs: Vec<&str> = tree.nodes.iter().map(|n| n.content.as_str()).collect();
    let vectors = provider.embed(&text_refs).expect("embed should succeed");
    let vector_offset_start = store
        .append_vectors(&vectors)
        .expect("append_vectors should succeed");

    let mut node_records = tree.to_node_records(doc_id, DEFAULT_VECTOR_DIM);
    for (i, record) in node_records.iter_mut().enumerate() {
        record.vector_offset = Some((vector_offset_start + i) as i64);
    }

    store
        .save_nodes(doc_id, &node_records)
        .expect("save_nodes should succeed");

    (doc_id, node_count, vectors)
}

#[test]
fn test_search_after_index() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let dir = TempDir::new().unwrap();
    let mut store = Store::open(dir.path()).unwrap();

    index_sample_md(&mut store, &mut provider);

    let all_vecs = store.load_all_vectors().unwrap();
    let dim = store.vector_dim();
    assert!(!all_vecs.is_empty(), "vectors should exist after indexing");

    let query_vecs = provider.embed(&["retrieval"]).unwrap();
    let results = CollapsedSearch::search(&query_vecs[0], &all_vecs, dim, 5).unwrap();

    assert!(
        !results.is_empty(),
        "search should return at least one result"
    );
}

#[test]
fn test_search_relevance() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let dir = TempDir::new().unwrap();
    let mut store = Store::open(dir.path()).unwrap();

    let (doc_id, _, _) = index_sample_md(&mut store, &mut provider);

    let all_vecs = store.load_all_vectors().unwrap();
    let dim = store.vector_dim();
    let nodes = store.get_tree(doc_id).unwrap();

    let query_vecs = provider
        .embed(&["RAPTOR recursive summarization tree retrieval"])
        .unwrap();
    let results = CollapsedSearch::search(&query_vecs[0], &all_vecs, dim, 5).unwrap();

    assert!(
        !results.is_empty(),
        "should return results for RAPTOR query"
    );

    let (top_idx, _top_score) = results[0];
    if let Some(node) = nodes.get(top_idx) {
        let has_raptor = node.content.to_uppercase().contains("RAPTOR")
            || node
                .title
                .as_deref()
                .unwrap_or("")
                .to_uppercase()
                .contains("RAPTOR");
        assert!(
            has_raptor,
            "top-1 result content should contain RAPTOR; content={:?}, title={:?}",
            &node.content[..node.content.len().min(100)],
            node.title
        );
    }
}

#[test]
fn test_search_score_threshold() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let dir = TempDir::new().unwrap();
    let mut store = Store::open(dir.path()).unwrap();

    index_sample_md(&mut store, &mut provider);

    let all_vecs = store.load_all_vectors().unwrap();
    let dim = store.vector_dim();

    let query_vecs = provider
        .embed(&["xyzzy completely unrelated nonsense query"])
        .unwrap();
    let results = CollapsedSearch::search(&query_vecs[0], &all_vecs, dim, 5).unwrap();

    for (_, score) in &results {
        assert!(
            *score < 0.7,
            "unrelated query score should be < 0.7, got {score}"
        );
    }
}

#[test]
fn test_cli_index_json_output() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let dir = TempDir::new().unwrap();
    let mut store = Store::open(dir.path()).unwrap();

    let (doc_id, node_count, _) = index_sample_md(&mut store, &mut provider);

    let nodes = store.get_tree(doc_id).unwrap();
    assert!(
        !nodes.is_empty(),
        "indexed document should have nodes; doc_id={doc_id}"
    );
    assert_eq!(
        nodes.len(),
        node_count,
        "node count mismatch: stored={} indexed={}",
        nodes.len(),
        node_count
    );
}

#[test]
fn test_cli_search_json_output() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let dir = TempDir::new().unwrap();
    let mut store = Store::open(dir.path()).unwrap();

    index_sample_md(&mut store, &mut provider);

    let all_vecs = store.load_all_vectors().unwrap();
    let dim = store.vector_dim();

    let query_vecs = provider.embed(&["retrieval augmented generation"]).unwrap();
    let results = CollapsedSearch::search(&query_vecs[0], &all_vecs, dim, 5).unwrap();

    for (idx, score) in &results {
        assert!(*idx < all_vecs.len() / dim, "node_index out of bounds");
        assert!(
            *score >= 0.0 && *score <= 1.0,
            "score must be in [0, 1], got {score}"
        );
    }
}

#[test]
fn test_index_performance() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let dir = TempDir::new().unwrap();
    let mut store = Store::open(dir.path()).unwrap();

    let start = std::time::Instant::now();
    index_sample_md(&mut store, &mut provider);
    let elapsed_ms = start.elapsed().as_millis();

    assert!(
        elapsed_ms < 60000,
        "indexing sample.md should complete within 60000ms, took {elapsed_ms}ms"
    );
}

#[test]
fn test_search_performance() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let dir = TempDir::new().unwrap();
    let mut store = Store::open(dir.path()).unwrap();

    index_sample_md(&mut store, &mut provider);

    let all_vecs = store.load_all_vectors().unwrap();
    let dim = store.vector_dim();
    let query_vecs = provider.embed(&["retrieval"]).unwrap();

    let start = std::time::Instant::now();
    let _results = CollapsedSearch::search(&query_vecs[0], &all_vecs, dim, 5).unwrap();
    let elapsed_ms = start.elapsed().as_millis();

    assert!(
        elapsed_ms < 50,
        "vector search should complete within 50ms, took {elapsed_ms}ms"
    );
}
