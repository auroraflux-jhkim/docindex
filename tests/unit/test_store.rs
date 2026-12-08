#![allow(clippy::cast_precision_loss)]
// DoD #9: SQLite + quantized vector store integrity
// Verify: cargo test --test test_store
// Expect: save -> load -> vector round-trip matches within quantization precision

#[cfg(test)]
mod tests {
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use docindex::{DocId, Error, NodeId, NodeType, SourceType};
    use tempfile::TempDir;

    fn make_store() -> (TempDir, Store) {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();
        (dir, store)
    }

    fn sample_doc() -> DocumentMeta {
        DocumentMeta::new(
            "/tmp/test.md",
            Some("Test Document".to_string()),
            SourceType::Markdown,
            3,
            0,
        )
    }

    fn sample_nodes(doc_id: DocId) -> Vec<NodeRecord> {
        vec![
            NodeRecord::new(
                NodeId::new(0),
                doc_id,
                None,
                0,
                NodeType::Root,
                Some("Root".to_string()),
                "root content",
            ),
            NodeRecord::new(
                NodeId::new(1),
                doc_id,
                Some(NodeId::new(0)),
                1,
                NodeType::Section,
                Some("Section A".to_string()),
                "section a content",
            ),
            NodeRecord::new(
                NodeId::new(2),
                doc_id,
                Some(NodeId::new(0)),
                1,
                NodeType::Section,
                Some("Section B".to_string()),
                "section b content",
            ),
        ]
    }

    #[test]
    fn test_store_save_document() {
        let (_dir, store) = make_store();
        let doc_id = store.save_document(&sample_doc()).unwrap();
        assert!(doc_id.get() > 0, "doc_id should be positive, got {doc_id}");
    }

    #[test]
    fn test_store_save_nodes() {
        let (_dir, store) = make_store();
        let doc_id = store.save_document(&sample_doc()).unwrap();
        let nodes = sample_nodes(doc_id);
        store.save_nodes(doc_id, &nodes).unwrap();

        let tree = store.get_tree(doc_id).unwrap();
        assert_eq!(tree.len(), 3, "should have 3 nodes, got {}", tree.len());

        let root = tree.iter().find(|n| n.level == 0).unwrap();
        let children: Vec<_> = tree
            .iter()
            .filter(|n| n.parent_id == Some(root.id))
            .collect();
        assert_eq!(children.len(), 2, "root should have 2 children");
    }

    #[test]
    fn test_store_append_vectors() {
        let (_dir, mut store) = make_store();

        let vec1 = vec![1.0f32; 768];
        let vec2 = vec![2.0f32; 768];

        let offset1 = store.append_vectors(std::slice::from_ref(&vec1)).unwrap();
        assert_eq!(offset1, 0, "first append should return offset 0");

        let offset2 = store.append_vectors(std::slice::from_ref(&vec2)).unwrap();
        assert_eq!(offset2, 1, "second append should return offset 1");

        let all = store.load_all_vectors().unwrap();
        assert_eq!(all.len(), 768 * 2);
        assert_eq!(all[0], 1.0f32);
        assert_eq!(all[768], 2.0f32);
    }

    #[test]
    fn test_store_vector_precision() {
        let (_dir, mut store) = make_store();

        let original: Vec<f32> = (0..768).map(|i| i as f32 * 0.001_337).collect();
        store
            .append_vectors(std::slice::from_ref(&original))
            .unwrap();

        let loaded = store.load_all_vectors().unwrap();
        assert_eq!(loaded.len(), 768);

        let cosine = docindex::index::cosine_similarity(&original, &loaded);
        assert!(
            cosine >= 0.999,
            "v2 SQ roundtrip cosine {cosine:.6} < 0.999"
        );
    }

    #[test]
    fn test_store_fts_search() {
        let (_dir, store) = make_store();
        let doc_id = store.save_document(&sample_doc()).unwrap();
        store.save_nodes(doc_id, &sample_nodes(doc_id)).unwrap();

        let results = store.search_fts("section a", 20).unwrap();
        assert!(
            !results.is_empty(),
            "FTS search for 'section a' should return results"
        );
    }

    #[test]
    fn test_store_duplicate_path() {
        let (_dir, store) = make_store();

        let doc = DocumentMeta::new(
            "/tmp/same_path.md",
            Some("First Title".to_string()),
            SourceType::Markdown,
            1,
            0,
        );
        let id1 = store.save_document(&doc).unwrap();

        let doc_updated = DocumentMeta::new(
            "/tmp/same_path.md",
            Some("Updated Title".to_string()),
            SourceType::Markdown,
            2,
            0,
        );
        let id2 = store.save_document(&doc_updated).unwrap();

        assert_eq!(id1, id2, "duplicate path should update, not insert new row");
    }

    #[test]
    fn test_store_get_tree() {
        let (_dir, store) = make_store();
        let doc_id = store.save_document(&sample_doc()).unwrap();
        store.save_nodes(doc_id, &sample_nodes(doc_id)).unwrap();

        let tree = store.get_tree(doc_id).unwrap();
        assert_eq!(tree.len(), 3);

        let titles: Vec<Option<String>> = tree.iter().map(|n| n.title.clone()).collect();
        assert!(titles.iter().any(|t| t.as_deref() == Some("Section A")));
        assert!(titles.iter().any(|t| t.as_deref() == Some("Section B")));
    }

    #[test]
    fn test_repack_v1_to_v2() {
        let dir = TempDir::new().unwrap();
        let vec_path = dir.path().join("vectors.bin");
        let dim = 768usize;

        let mut rng_state: u32 = 42;
        let mut vectors: Vec<Vec<f32>> = Vec::new();
        for _ in 0..10 {
            let v: Vec<f32> = (0..dim)
                .map(|_| {
                    rng_state = rng_state.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    (rng_state as f32 / u32::MAX as f32) * 2.0 - 1.0
                })
                .collect();
            vectors.push(v);
        }
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&vec_path).unwrap();
            for v in &vectors {
                for &val in v {
                    f.write_all(&val.to_le_bytes()).unwrap();
                }
            }
        }
        let original_size = std::fs::metadata(&vec_path).unwrap().len();

        let _store = Store::open(dir.path()).unwrap();

        let repacked = docindex::store::repack_vectors(dir.path(), dim).unwrap();
        assert_eq!(repacked.vectors, 10);
        assert!(repacked.saved_bytes > 0);

        let bak_path = dir.path().join("vectors.bin.bak");
        assert!(bak_path.exists());
        assert_eq!(std::fs::metadata(&bak_path).unwrap().len(), original_size);

        let store = Store::open(dir.path()).unwrap();
        let loaded = store.load_all_vectors().unwrap();
        assert_eq!(loaded.len(), 10 * dim);

        for (i, orig) in vectors.iter().enumerate() {
            let decoded = &loaded[i * dim..(i + 1) * dim];
            let cosine = docindex::index::cosine_similarity(orig, decoded);
            assert!(cosine >= 0.999, "vector {i} cosine={cosine}");
        }
    }

    #[test]
    fn test_repack_already_v2() {
        let (dir, _store) = make_store();
        let result = docindex::store::repack_vectors(dir.path(), 768);
        assert!(matches!(result, Err(Error::AlreadyRepacked)));
        assert!(result.unwrap_err().to_string().contains("already v2"));
    }

    #[test]
    fn test_get_all_documents_with_mtime() {
        let (_dir, store) = make_store();
        let id1 = store
            .save_document(&DocumentMeta::new(
                "/a.md",
                None,
                SourceType::Markdown,
                1,
                111,
            ))
            .unwrap();
        let id2 = store
            .save_document(&DocumentMeta::new("/b.pdf", None, SourceType::Pdf, 2, 222))
            .unwrap();

        let docs = store.get_all_documents_with_mtime().unwrap();
        assert_eq!(docs.len(), 2);
        assert!(docs.iter().any(|d| d.id == id1 && d.file_mtime == 111));
        assert!(docs.iter().any(|d| d.id == id2 && d.file_mtime == 222));
    }
}
