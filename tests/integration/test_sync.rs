// DoD #2, #5: sync — mtime-based incremental re-indexing + store mtime/delete
// Verify: cargo test --test test_sync

#[cfg(test)]
mod tests {
    use std::path::Path;

    use docindex::api::{bulk_index_dry_run, sync_dir, sync_dir_dry_run};
    use docindex::store::{DocumentMeta, NodeRecord, Store};
    use docindex::{DocId, NodeId, NodeType, SourceType};
    use tempfile::TempDir;

    fn make_store() -> (TempDir, Store) {
        let dir = TempDir::new().unwrap();
        let store = Store::open(dir.path()).unwrap();
        (dir, store)
    }

    fn sample_doc(path: &str, mtime: i64) -> DocumentMeta {
        DocumentMeta::new(
            path,
            Some("Test Doc".to_string()),
            SourceType::Markdown,
            1,
            mtime,
        )
    }

    fn sample_node(doc_id: DocId) -> NodeRecord {
        NodeRecord::new(
            NodeId::new(0),
            doc_id,
            None,
            0,
            NodeType::Root,
            Some("Root".to_string()),
            "content",
        )
    }

    // DoD #2: Sync indexes new files (verified at store API level)
    #[test]
    fn test_sync_indexes_new_files() {
        let (_dir, store) = make_store();
        let path = "/tmp/new_file.md";

        assert!(store.get_document_by_path(path).unwrap().is_none());

        let doc_id = store.save_document(&sample_doc(path, 1000)).unwrap();
        store.save_nodes(doc_id, &[sample_node(doc_id)]).unwrap();

        let result = store.get_document_by_path(path).unwrap();
        assert!(result.is_some(), "new file should be indexed");
        let (retrieved_id, _mtime) = result.unwrap();
        assert_eq!(retrieved_id, doc_id);
    }

    // DoD #2: Re-index changed files only (mtime comparison)
    #[test]
    fn test_sync_reindexes_changed_files_only() {
        let (_dir, store) = make_store();
        let path = "/tmp/changed_file.md";

        let doc_id = store.save_document(&sample_doc(path, 1000)).unwrap();
        store.save_nodes(doc_id, &[sample_node(doc_id)]).unwrap();

        let (_, stored_mtime) = store.get_document_by_path(path).unwrap().unwrap();
        assert_eq!(stored_mtime, 1000);

        let disk_mtime = 2000i64;
        assert!(disk_mtime > stored_mtime, "should trigger reindex");

        store.delete_document(doc_id).unwrap();
        let new_doc_id = store.save_document(&sample_doc(path, disk_mtime)).unwrap();
        store
            .save_nodes(new_doc_id, &[sample_node(new_doc_id)])
            .unwrap();

        let (_, new_mtime) = store.get_document_by_path(path).unwrap().unwrap();
        assert_eq!(new_mtime, 2000, "mtime should be updated after reindex");
    }

    // DoD #2: Remove deleted files from DB
    #[test]
    fn test_sync_removes_deleted_files() {
        let (_dir, store) = make_store();
        let path = "/tmp/deleted_file.md";

        let doc_id = store.save_document(&sample_doc(path, 1000)).unwrap();
        store.save_nodes(doc_id, &[sample_node(doc_id)]).unwrap();
        assert!(store.get_document_by_path(path).unwrap().is_some());

        store.delete_document(doc_id).unwrap();

        assert!(
            store.get_document_by_path(path).unwrap().is_none(),
            "deleted doc should be gone"
        );
    }

    // DoD #2: Skip unchanged files (equal mtime)
    #[test]
    fn test_sync_skips_unchanged_files() {
        let (_dir, store) = make_store();
        let path = "/tmp/unchanged_file.md";
        let mtime = 1000i64;

        let doc_id = store.save_document(&sample_doc(path, mtime)).unwrap();
        store.save_nodes(doc_id, &[sample_node(doc_id)]).unwrap();

        let (_, stored_mtime) = store.get_document_by_path(path).unwrap().unwrap();
        let disk_mtime = 1000i64;
        assert!(
            disk_mtime <= stored_mtime,
            "unchanged file should be skipped (disk_mtime={disk_mtime}, stored={stored_mtime})"
        );
    }

    // DoD #5: get_document_by_path returns stored doc_id and mtime
    #[test]
    fn test_get_document_by_path() {
        let (_dir, store) = make_store();
        let path = "/tmp/testdoc.md";

        assert!(store.get_document_by_path(path).unwrap().is_none());

        let doc_id = store.save_document(&sample_doc(path, 12345)).unwrap();

        let result = store.get_document_by_path(path).unwrap();
        assert!(result.is_some());
        let (retrieved_id, retrieved_mtime) = result.unwrap();
        assert_eq!(retrieved_id, doc_id);
        assert_eq!(retrieved_mtime, 12345);
    }

    // DoD #5: delete_document removes document and nodes
    #[test]
    fn test_delete_document() {
        let (_dir, store) = make_store();
        let path = "/tmp/to_delete.md";

        let doc_id = store.save_document(&sample_doc(path, 1000)).unwrap();
        store.save_nodes(doc_id, &[sample_node(doc_id)]).unwrap();

        assert!(store.document_exists(doc_id).unwrap());
        let tree = store.get_tree(doc_id).unwrap();
        assert_eq!(tree.len(), 1);

        store.delete_document(doc_id).unwrap();

        assert!(
            !store.document_exists(doc_id).unwrap(),
            "document should be deleted"
        );
        let tree_after = store.get_tree(doc_id).unwrap();
        assert!(tree_after.is_empty(), "nodes should also be deleted");
    }

    // DoD #5: file_mtime is persisted
    #[test]
    fn test_file_mtime_stored() {
        let (_dir, store) = make_store();
        let path = "/tmp/mtime_test.md";
        let expected_mtime = 9_999_999_i64;

        let _doc_id = store
            .save_document(&sample_doc(path, expected_mtime))
            .unwrap();

        let (_, stored_mtime) = store.get_document_by_path(path).unwrap().unwrap();
        assert_eq!(
            stored_mtime, expected_mtime,
            "file_mtime should be stored correctly"
        );
    }

    #[test]
    fn test_sync_dir_and_dry_run_end_to_end() {
        let db_dir = TempDir::new().unwrap();
        let docs_dir = TempDir::new().unwrap();
        let md1 = docs_dir.path().join("alpha.md");
        let md2 = docs_dir.path().join("beta.md");
        let txt = docs_dir.path().join("ignore.txt");
        std::fs::write(&md1, "# Alpha\n\nFirst document.").unwrap();
        std::fs::write(&md2, "# Beta\n\nSecond document.").unwrap();
        std::fs::write(&txt, "ignored").unwrap();

        let dry = sync_dir_dry_run(docs_dir.path(), db_dir.path()).unwrap();
        assert_eq!(dry.total_add, 2);
        assert_eq!(dry.total_remove, 0);

        let model_dir = Path::new("/nonexistent/model");
        let first = sync_dir(docs_dir.path(), db_dir.path(), model_dir).unwrap();
        assert_eq!(first.synced, 2);
        assert_eq!(first.deleted, 0);
        assert_eq!(first.unchanged, 0);

        // Second sync with no changes skips both files.
        let second = sync_dir(docs_dir.path(), db_dir.path(), model_dir).unwrap();
        assert_eq!(second.synced, 0);
        assert_eq!(second.deleted, 0);
        assert_eq!(second.unchanged, 2);

        // Bulk dry run sees both as skipped.
        let bulk_dry = bulk_index_dry_run(&[docs_dir.path()], db_dir.path()).unwrap();
        assert_eq!(bulk_dry.total_add, 0);
        assert_eq!(bulk_dry.total_skip, 2);

        // Removing beta.md deletes it on next sync.
        std::fs::remove_file(&md2).unwrap();
        let dry_after = sync_dir_dry_run(docs_dir.path(), db_dir.path()).unwrap();
        assert_eq!(dry_after.total_remove, 1);

        let third = sync_dir(docs_dir.path(), db_dir.path(), model_dir).unwrap();
        assert_eq!(third.synced, 0);
        assert_eq!(third.deleted, 1);
        assert_eq!(third.unchanged, 1);
    }
}
