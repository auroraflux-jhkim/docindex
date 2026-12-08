// DoD #3: watch — notify + tokio file-watching daemon
// Verify: cargo test --test test_watch

#[cfg(test)]
mod tests {
    use std::io::Write;

    use docindex::{Store, WatchAction, process_watch_event};
    use notify::EventKind;
    use notify::event::{CreateKind, DataChange, ModifyKind, RemoveKind};
    use tempfile::TempDir;

    fn make_store(dir: &TempDir) -> Store {
        Store::open(dir.path()).unwrap()
    }

    fn write_md(path: &std::path::Path, content: &str) {
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
    }

    // DoD #3: Detect file creation -> auto-index
    #[test]
    fn test_watch_detects_new_file() {
        let db_dir = TempDir::new().unwrap();
        let watch_dir = TempDir::new().unwrap();
        let md_path = watch_dir.path().join("hello.md");
        write_md(&md_path, "# Hello\nThis is a test document.");

        let mut store = make_store(&db_dir);
        let result = process_watch_event(
            &md_path,
            EventKind::Create(CreateKind::File),
            db_dir.path(),
            None,
            &mut store,
        )
        .unwrap();

        assert_eq!(result, Some(WatchAction::Indexed));
        assert!(
            store
                .get_document_by_path(&md_path.to_string_lossy())
                .unwrap()
                .is_some()
        );
    }

    // DoD #3: Detect file modification -> re-index
    #[test]
    fn test_watch_detects_modified_file() {
        let db_dir = TempDir::new().unwrap();
        let watch_dir = TempDir::new().unwrap();
        let md_path = watch_dir.path().join("doc.md");
        write_md(&md_path, "# Original\nOriginal content.");

        let mut store = make_store(&db_dir);

        process_watch_event(
            &md_path,
            EventKind::Create(CreateKind::File),
            db_dir.path(),
            None,
            &mut store,
        )
        .unwrap();

        let (first_doc_id, _) = store
            .get_document_by_path(&md_path.to_string_lossy())
            .unwrap()
            .unwrap();

        write_md(&md_path, "# Modified\nModified content.");

        let result = process_watch_event(
            &md_path,
            EventKind::Modify(ModifyKind::Data(DataChange::Content)),
            db_dir.path(),
            None,
            &mut store,
        )
        .unwrap();

        assert_eq!(result, Some(WatchAction::Indexed));

        assert!(
            store
                .get_document_by_path(&md_path.to_string_lossy())
                .unwrap()
                .is_some(),
            "document should exist in DB after modify re-index"
        );

        let fts_results = store.search_fts("Modified", 20).unwrap();
        assert!(
            !fts_results.is_empty(),
            "modified content should be indexed in FTS"
        );
        let _ = first_doc_id;
    }

    // DoD #3: Detect file deletion -> remove from DB
    #[test]
    fn test_watch_detects_deleted_file() {
        let db_dir = TempDir::new().unwrap();
        let watch_dir = TempDir::new().unwrap();
        let md_path = watch_dir.path().join("todelete.md");
        write_md(&md_path, "# Delete Me\nThis will be deleted.");

        let mut store = make_store(&db_dir);

        process_watch_event(
            &md_path,
            EventKind::Create(CreateKind::File),
            db_dir.path(),
            None,
            &mut store,
        )
        .unwrap();

        assert!(
            store
                .get_document_by_path(&md_path.to_string_lossy())
                .unwrap()
                .is_some()
        );

        std::fs::remove_file(&md_path).unwrap();

        let result = process_watch_event(
            &md_path,
            EventKind::Remove(RemoveKind::File),
            db_dir.path(),
            None,
            &mut store,
        )
        .unwrap();

        assert_eq!(result, Some(WatchAction::Removed));
        assert!(
            store
                .get_document_by_path(&md_path.to_string_lossy())
                .unwrap()
                .is_none()
        );
    }

    // DoD #3: Ignore non-target files (such as .txt)
    #[test]
    fn test_watch_ignores_non_target_files() {
        let db_dir = TempDir::new().unwrap();
        let watch_dir = TempDir::new().unwrap();
        let txt_path = watch_dir.path().join("notes.txt");
        std::fs::write(&txt_path, "plain text").unwrap();

        let mut store = make_store(&db_dir);
        let result = process_watch_event(
            &txt_path,
            EventKind::Create(CreateKind::File),
            db_dir.path(),
            None,
            &mut store,
        )
        .unwrap();

        assert_eq!(result, None, ".txt files should be ignored");
        assert!(
            store
                .get_document_by_path(&txt_path.to_string_lossy())
                .unwrap()
                .is_none()
        );
    }
}
