use docindex::embed::provider::{EmbedProvider, OrtProvider};
use docindex::ingest::MarkdownParser;
use docindex::store::{DocumentMeta, NodeRecord, Store};
use std::path::PathBuf;
use tempfile::TempDir;

fn model_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap();
    PathBuf::from(home).join(".docindex/models/nomic-embed-text-v1.5")
}

fn get_provider() -> Option<OrtProvider> {
    let dir = model_dir();
    if !dir.join("onnx/model.onnx").exists() && !dir.join("model.onnx").exists() {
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
    // Resolve fixtures/sample.md relative to CARGO_MANIFEST_DIR
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    PathBuf::from(manifest).join("fixtures/sample.md")
}

/// Convert DocumentTree nodes into NodeRecord list suitable for Store::save_nodes.
/// Uses the nodes slice index as the local id, matching Store::save_nodes parent_id remapping.
fn tree_to_node_records(tree: &docindex::ingest::DocumentTree, doc_id: i64) -> Vec<NodeRecord> {
    tree.nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            // Find which node (by index) lists this node as a child to derive parent_id
            let parent_id: Option<i64> = tree
                .nodes
                .iter()
                .enumerate()
                .find(|(_, candidate)| candidate.children.contains(&i))
                .map(|(parent_idx, _)| parent_idx as i64);

            NodeRecord {
                id: i as i64,
                doc_id,
                parent_id,
                level: node.level as i64,
                node_type: if node.level == 0 {
                    "root".to_string()
                } else {
                    "section".to_string()
                },
                title: node.title.clone(),
                content: node.content.clone(),
                start_offset: node.start_offset as i64,
                end_offset: node.end_offset as i64,
                vector_offset: None,
                vector_dim: 768,
            }
        })
        .collect()
}

/// Index sample.md into the given store. Returns (doc_id, node count, vector count).
fn index_sample_md(store: &mut Store, provider: &mut OrtProvider) -> (i64, usize, usize) {
    let md_path = sample_md_path();
    let content = std::fs::read_to_string(&md_path).expect("fixtures/sample.md should exist");

    let tree = MarkdownParser::parse(&content).expect("parse should succeed");
    let node_count = tree.nodes.len();

    let doc = DocumentMeta {
        path: md_path.to_string_lossy().to_string(),
        title: tree.nodes[0].title.clone(),
        source_type: "markdown".to_string(),
        chunk_count: node_count as i64,
        file_mtime: 0,
    };
    let doc_id = store
        .save_document(&doc)
        .expect("save_document should succeed");

    // Embed each node's content (skip nodes with empty content)
    let texts: Vec<String> = tree.nodes.iter().map(|n| n.content.clone()).collect();
    let text_refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();

    let vectors = provider.embed(&text_refs).expect("embed should succeed");
    let vector_offset_start = store
        .append_vectors(&vectors)
        .expect("append_vectors should succeed");

    // Build node records with vector offsets
    let mut node_records = tree_to_node_records(&tree, doc_id);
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
        all_vectors.len() % 768,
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

    // Root node at level 0 must exist
    let root = nodes.iter().find(|n| n.level == 0);
    assert!(root.is_some(), "root node (level=0) should exist");

    // At least one child node at level > 0
    let has_children = nodes.iter().any(|n| n.level > 0);
    assert!(has_children, "should have child nodes at level > 0");

    // Every non-root node's parent_id should point to an existing node id
    let root_id = root.unwrap().id;
    let all_ids: std::collections::HashSet<i64> = nodes.iter().map(|n| n.id).collect();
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

    // First index
    let (doc_id_1, node_count_1, _) = index_sample_md(&mut store, &mut provider);
    let tree_1 = store.get_tree(doc_id_1).unwrap();

    // Second index of the same file
    let (doc_id_2, node_count_2, _) = index_sample_md(&mut store, &mut provider);
    let tree_2 = store.get_tree(doc_id_2).unwrap();

    // Same path should upsert to the same doc_id
    assert_eq!(
        doc_id_1, doc_id_2,
        "re-indexing same file should reuse doc_id (upsert)"
    );

    // Node count should be the same (no duplicates)
    assert_eq!(
        tree_1.len(),
        tree_2.len(),
        "re-indexed tree should have same node count: first={} second={}",
        tree_1.len(),
        tree_2.len()
    );
    assert_eq!(node_count_1, node_count_2);
}
