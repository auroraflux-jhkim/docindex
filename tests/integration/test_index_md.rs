#![allow(clippy::cast_possible_wrap)]

use std::path::PathBuf;

use docindex::embed::provider::{EmbedProvider, OrtProvider};
use docindex::ingest::MarkdownParser;
use docindex::store::{DocumentMeta, Store};
use docindex::{DEFAULT_VECTOR_DIM, DocId, NodeId, SourceType};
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

fn index_sample_md(store: &mut Store, provider: &mut OrtProvider) -> (DocId, usize, usize) {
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

    (doc_id, node_count, vectors.len())
}

#[test]
fn test_index_markdown_end_to_end() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let dir = TempDir::new().unwrap();
    let mut store = Store::open(dir.path()).unwrap();

    let (doc_id, _, _) = index_sample_md(&mut store, &mut provider);

    let tree = store.get_tree(doc_id).unwrap();
    assert!(!tree.is_empty(), "tree should have nodes after indexing");

    let all_vectors = store.load_all_vectors().unwrap();
    assert!(
        !all_vectors.is_empty(),
        "vectors.bin should have data after indexing"
    );
    assert_eq!(
        all_vectors.len() % DEFAULT_VECTOR_DIM,
        0,
        "vector count should be multiple of 768"
    );
}

#[test]
fn test_index_markdown_tree_structure() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let dir = TempDir::new().unwrap();
    let mut store = Store::open(dir.path()).unwrap();

    let (doc_id, _, _) = index_sample_md(&mut store, &mut provider);

    let nodes = store.get_tree(doc_id).unwrap();
    assert!(!nodes.is_empty());

    let root = nodes.iter().find(|n| n.level == 0);
    assert!(root.is_some(), "root node (level=0) should exist");

    let has_children = nodes.iter().any(|n| n.level > 0);
    assert!(has_children, "should have child nodes at level > 0");

    let root_id = root.unwrap().id;
    let all_ids: std::collections::HashSet<NodeId> = nodes.iter().map(|n| n.id).collect();
    for node in &nodes {
        if node.id == root_id {
            continue;
        }
        if let Some(pid) = node.parent_id {
            assert!(
                all_ids.contains(&pid),
                "node {} has parent_id {} which does not exist",
                node.id,
                pid
            );
        }
    }
}

#[test]
fn test_index_markdown_reindex() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let dir = TempDir::new().unwrap();
    let mut store = Store::open(dir.path()).unwrap();

    let (doc_id_1, node_count_1, _) = index_sample_md(&mut store, &mut provider);
    let tree_1 = store.get_tree(doc_id_1).unwrap();

    let (doc_id_2, node_count_2, _) = index_sample_md(&mut store, &mut provider);
    let tree_2 = store.get_tree(doc_id_2).unwrap();

    assert_eq!(
        doc_id_1, doc_id_2,
        "re-indexing same file should reuse doc_id (upsert)"
    );
    assert_eq!(
        tree_1.len(),
        tree_2.len(),
        "re-indexed tree should have same node count: first={} second={}",
        tree_1.len(),
        tree_2.len()
    );
    assert_eq!(node_count_1, node_count_2);
}
