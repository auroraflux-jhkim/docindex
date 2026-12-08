// DoD #9: SQLite + mmap store integrity
// Verify: cargo test --test test_store
// Expect: save -> load -> vector round-trip matches within quantization precision

#[cfg(test)]
mod tests {
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use tempfile::TempDir;

    fn make_store() -> (TempDir, Store) {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();
        (dir, store)
    }

    fn sample_doc() -> DocumentMeta {
        DocumentMeta {
            path: "/tmp/test.md".to_string(),
            title: Some("Test Document".to_string()),
            source_type: "markdown".to_string(),
            chunk_count: 3,
            file_mtime: 0,
        }
    }

    fn sample_nodes(doc_id: i64) -> Vec<NodeRecord> {
        vec![
            NodeRecord {
                id: 0,
                doc_id,
                parent_id: None,
                level: 0,
                node_type: "root".to_string(),
                title: Some("Root".to_string()),
                content: "root content".to_string(),
                start_offset: 0,
                end_offset: 100,
                vector_offset: None,
                vector_dim: 768,
            },
            NodeRecord {
                id: 1,
                doc_id,
                parent_id: Some(0),
                level: 1,
                node_type: "section".to_string(),
                title: Some("Section A".to_string()),
                content: "section a content".to_string(),
                start_offset: 0,
                end_offset: 50,
                vector_offset: None,
                vector_dim: 768,
            },
            NodeRecord {
                id: 2,
                doc_id,
                parent_id: Some(0),
                level: 1,
                node_type: "section".to_string(),
                title: Some("Section B".to_string()),
                content: "section b content".to_string(),
                start_offset: 50,
                end_offset: 100,
                vector_offset: None,
                vector_dim: 768,
            },
        ]
    }

    #[test]
    fn test_store_save_document() {
        let (_dir, store) = make_store();
        let doc_id = store.save_document(&sample_doc()).unwrap();
        assert!(doc_id > 0, "doc_id should be positive, got {doc_id}");
    }

    #[test]
    fn test_store_save_nodes() {
        let (_dir, store) = make_store();
        let doc_id = store.save_document(&sample_doc()).unwrap();
        let nodes = sample_nodes(doc_id);
        store.save_nodes(doc_id, &nodes).unwrap();

        let tree = store.get_tree(doc_id).unwrap();
        assert_eq!(tree.len(), 3, "should have 3 nodes, got {}", tree.len());

        // Verify parent-child relationships are preserved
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

        // v2 SQ format: values are quantized to i8, so we check cosine similarity ≥ 0.999
        let original: Vec<f32> = (0..768).map(|i| i as f32 * 0.001_337).collect();
        store
            .append_vectors(std::slice::from_ref(&original))
            .unwrap();

        let loaded = store.load_all_vectors().unwrap();
        assert_eq!(loaded.len(), 768);

        let dot: f32 = original
            .iter()
            .zip(loaded.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        let norm_a: f32 = original.iter().map(|&a| a * a).sum::<f32>().sqrt();
        let norm_b: f32 = loaded.iter().map(|&b| b * b).sum::<f32>().sqrt();
        let cosine = if norm_a > 1e-10 && norm_b > 1e-10 {
            dot / (norm_a * norm_b)
        } else {
            0.0
        };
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

        let doc = DocumentMeta {
            path: "/tmp/same_path.md".to_string(),
            title: Some("First Title".to_string()),
            source_type: "markdown".to_string(),
            chunk_count: 1,
            file_mtime: 0,
        };
        let id1 = store.save_document(&doc).unwrap();

        let doc_updated = DocumentMeta {
            path: "/tmp/same_path.md".to_string(),
            title: Some("Updated Title".to_string()),
            source_type: "markdown".to_string(),
            chunk_count: 2,
            file_mtime: 0,
        };
        let id2 = store.save_document(&doc_updated).unwrap();

        // Same path should resolve to same id (upsert)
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
        // Create a v1 (raw f32) vectors.bin manually
        let dir = TempDir::new().unwrap();
        let vec_path = dir.path().join("vectors.bin");
        let dim = 768usize;

        // Write 10 random f32 vectors as raw v1
        let mut rng_state: u32 = 42;
        let mut vectors: Vec<Vec<f32>> = Vec::new();
        for _ in 0..10 {
            let v: Vec<f32> = (0..dim)
                .map(|_| {
                    rng_state = rng_state.wrapping_mul(1103515245).wrapping_add(12345);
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

        // Also need index.db for Store to work
        let _store = Store::open(dir.path()).unwrap();

        // Repack
        let (count, saved) = docindex::store::repack_vectors(dir.path(), dim).unwrap();
        assert_eq!(count, 10);
        assert!(saved > 0);

        // Verify backup exists
        let bak_path = dir.path().join("vectors.bin.bak");
        assert!(bak_path.exists());
        assert_eq!(std::fs::metadata(&bak_path).unwrap().len(), original_size);

        // Verify v2 file is loadable and cosine ≥ 0.999
        let store = Store::open(dir.path()).unwrap();
        let loaded = store.load_all_vectors().unwrap();
        assert_eq!(loaded.len(), 10 * dim);

        for i in 0..10 {
            let orig = &vectors[i];
            let decoded = &loaded[i * dim..(i + 1) * dim];
            let dot: f32 = orig.iter().zip(decoded).map(|(a, b)| a * b).sum();
            let norm_a: f32 = orig.iter().map(|x| x * x).sum::<f32>().sqrt();
            let norm_b: f32 = decoded.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cosine = dot / (norm_a * norm_b + 1e-10);
            assert!(cosine >= 0.999, "vector {} cosine={}", i, cosine);
        }
    }

    #[test]
    fn test_repack_already_v2() {
        let (dir, _store) = make_store();
        // Store creates v2 by default, so repack should fail
        let result = docindex::store::repack_vectors(dir.path(), 768);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("already v2"));
    }
}
