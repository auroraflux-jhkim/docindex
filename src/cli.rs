//! Command-line interface (`clap`) and filesystem watcher orchestration.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use serde_json::json;

use crate::api;
use crate::error::{Error, Result};
use crate::hardening::{SafePath, ValidatedQuery};
use crate::index::search::SearchStrategy;
use crate::schema;
use crate::store::{self, Store};
use crate::types::{DEFAULT_VECTOR_DIM, DocId, SourceType, WatchAction};

/// Debounce window for coalescing rapid filesystem notifications in `docindex watch`.
const WATCH_DEBOUNCE: Duration = Duration::from_millis(500);

/// Bounded channel capacity between the OS file watcher thread and the async event loop.
const WATCH_CHANNEL_CAPACITY: usize = 100;

/// Top-level CLI arguments for `docindex`.
#[derive(Parser)]
#[command(name = "docindex", version, about = "Lightweight document indexer")]
pub struct Cli {
    /// Path to the docindex data directory
    #[arg(long, global = true)]
    pub db: Option<PathBuf>,

    /// Subcommand to execute.
    #[command(subcommand)]
    pub command: Commands,
}

/// Available `docindex` CLI subcommands.
#[derive(Subcommand)]
pub enum Commands {
    /// Index a markdown or PDF file
    Index {
        /// File path to index
        path: PathBuf,
        /// ONNX model directory (embedding)
        #[arg(long)]
        model: Option<PathBuf>,
    },
    /// Search the index
    Search {
        /// Query string
        query: String,
        /// Number of results
        #[arg(long, default_value = "5")]
        top: usize,
        /// ONNX model directory (embedding)
        #[arg(long)]
        model: Option<PathBuf>,
        /// Output enriched JSON (with content, path)
        #[arg(long)]
        json: bool,
    },
    /// Show document tree structure
    Tree {
        /// Document ID
        doc_id: i64,
        /// Maximum depth to display
        #[arg(long)]
        depth: Option<usize>,
    },
    /// Show database statistics
    Info,
    /// Sync a directory (index new/changed, remove deleted)
    Sync {
        /// Directory to sync
        dir: PathBuf,
        /// ONNX model directory
        #[arg(long)]
        model: Option<PathBuf>,
        /// Scan only, do not modify DB
        #[arg(long)]
        dry_run: bool,
    },
    /// Export document tree as JSON
    Export {
        /// Document ID
        doc_id: i64,
    },
    /// Watch a directory for changes (auto-index)
    Watch {
        /// Directory to watch
        dir: PathBuf,
        /// ONNX model directory
        #[arg(long)]
        model: Option<PathBuf>,
    },
    /// Bulk-index directories recursively (model loaded once)
    Bulk {
        /// Directories to index
        dirs: Vec<PathBuf>,
        /// ONNX model directory
        #[arg(long)]
        model: Option<PathBuf>,
        /// Scan only, do not modify DB
        #[arg(long)]
        dry_run: bool,
    },
    /// Print JSON Schema for a subcommand's parameters
    Schema {
        /// Subcommand name (e.g. "search", "info"). Omit for --list.
        command: Option<String>,
        /// List available schema names
        #[arg(long)]
        list: bool,
    },
    /// Repack vectors.bin from f32 to SQ int8 (4x compression)
    Repack,
    /// Start docindex as a server (MCP/HTTP)
    Serve {
        /// MCP stdio mode
        #[arg(long)]
        mcp: bool,
        /// HTTP mode
        #[arg(long)]
        http: bool,
        /// Bind all (MCP + HTTP)
        #[arg(long)]
        all: bool,
        /// HTTP bind address (use 0.0.0.0 to listen on all interfaces; there is no built-in authentication)
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// HTTP port
        #[arg(long, default_value = "8400")]
        port: u16,
        /// ONNX model directory
        #[arg(long)]
        model: Option<PathBuf>,
    },
}

/// Resolved server transport mode for `docindex serve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServeMode {
    Mcp,
    Http,
    All,
}

impl ServeMode {
    fn from_flags(mcp: bool, http: bool, all: bool) -> Result<Self> {
        if all || (mcp && http) {
            Ok(Self::All)
        } else if mcp {
            Ok(Self::Mcp)
        } else if http {
            Ok(Self::Http)
        } else {
            Err(Error::Usage(
                "specify --mcp, --http, or --all. Run `docindex serve --help` for usage."
                    .to_string(),
            ))
        }
    }
}

/// Executes a parsed [`Cli`] command.
///
/// # Errors
///
/// Returns a typed [`Error`] whose [`Error::code`] determines the structured JSON error code
/// emitted by the binary entry point.
pub fn run(cli: Cli) -> Result<()> {
    let db_dir = cli.db.unwrap_or_else(default_db_dir);

    match cli.command {
        Commands::Index { path, model } => cmd_index(&path, &db_dir, model.as_deref()),
        Commands::Search {
            query,
            top,
            model,
            json: output_json,
        } => cmd_search(&query, top, &db_dir, model.as_deref(), output_json),
        Commands::Tree { doc_id, depth } => cmd_tree(DocId::new(doc_id), depth, &db_dir),
        Commands::Info => cmd_info(&db_dir),
        Commands::Sync {
            dir,
            model,
            dry_run,
        } => cmd_sync(&dir, &db_dir, model.as_deref(), dry_run),
        Commands::Export { doc_id } => cmd_export(DocId::new(doc_id), &db_dir),
        Commands::Watch { dir, model } => {
            let safe_dir = SafePath::new(dir)?;
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(cmd_watch(safe_dir.as_path(), &db_dir, model.as_deref()))
        }
        Commands::Bulk {
            dirs,
            model,
            dry_run,
        } => cmd_bulk(&dirs, &db_dir, model.as_deref(), dry_run),
        Commands::Repack => cmd_repack(&db_dir),
        Commands::Schema { command, list } => cmd_schema(command.as_deref(), list),
        Commands::Serve {
            mcp,
            http,
            all,
            host,
            port,
            model,
        } => {
            let mode = ServeMode::from_flags(mcp, http, all)?;
            let model_dir = api::resolve_model_dir(model.as_deref());
            cmd_serve(mode, db_dir, model_dir, host, port)
        }
    }
}

fn cmd_index(path: &Path, db_dir: &Path, model: Option<&Path>) -> Result<()> {
    let safe_path = SafePath::new(path)?;
    let start = Instant::now();
    let model_dir = api::resolve_model_dir(model);
    let result = api::index_file(safe_path.as_path(), db_dir, &model_dir)?;
    let elapsed_ms = start.elapsed().as_millis();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "doc_id": result.doc_id,
            "title": result.title,
            "source_type": result.source_type,
            "chunks": result.nodes,
            "nodes": result.nodes,
            "elapsed_ms": elapsed_ms,
        }))?
    );
    Ok(())
}

fn cmd_search(
    query: &str,
    top: usize,
    db_dir: &Path,
    model: Option<&Path>,
    output_json: bool,
) -> Result<()> {
    let validated = ValidatedQuery::new(query)?;
    let model_dir = api::resolve_model_dir(model);
    let results = api::search_query(
        db_dir,
        &model_dir,
        validated.as_str(),
        top,
        SearchStrategy::Collapsed,
    )?;

    if output_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "query": validated.as_str(),
                "results": results,
            }))?
        );
    } else {
        let simple: Vec<serde_json::Value> = results
            .iter()
            .map(|r| json!({ "node_index": r.node_id, "score": r.score }))
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "query": validated.as_str(),
                "results": simple,
            }))?
        );
    }
    Ok(())
}

fn cmd_tree(doc_id: DocId, depth: Option<usize>, db_dir: &Path) -> Result<()> {
    let store = Store::open(db_dir)?;
    let nodes = store.get_tree(doc_id)?;
    if nodes.is_empty() {
        println!(
            "{}",
            json!({ "error": "document not found", "doc_id": doc_id })
        );
        return Ok(());
    }
    let tree_json = api::build_tree_json(&nodes, depth.unwrap_or(usize::MAX));
    println!("{}", serde_json::to_string_pretty(&tree_json)?);
    Ok(())
}

fn cmd_info(db_dir: &Path) -> Result<()> {
    let result = api::get_info(db_dir)?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn cmd_sync(dir: &Path, db_dir: &Path, model: Option<&Path>, dry_run: bool) -> Result<()> {
    let safe_dir = SafePath::new(dir)?;
    if dry_run {
        let result = api::sync_dir_dry_run(safe_dir.as_path(), db_dir)?;
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else {
        let model_dir = api::resolve_model_dir(model);
        let result = api::sync_dir(safe_dir.as_path(), db_dir, &model_dir)?;
        println!("{}", serde_json::to_string_pretty(&result)?);
    }
    Ok(())
}

fn cmd_export(doc_id: DocId, db_dir: &Path) -> Result<()> {
    let tree_json = api::export_tree(doc_id, db_dir)?;
    println!("{}", serde_json::to_string_pretty(&tree_json)?);
    Ok(())
}

fn cmd_bulk(dirs: &[PathBuf], db_dir: &Path, model: Option<&Path>, dry_run: bool) -> Result<()> {
    let safe_dirs: Vec<SafePath> = dirs
        .iter()
        .map(|d| SafePath::new(d.as_path()))
        .collect::<std::result::Result<_, _>>()?;
    let dir_refs: Vec<&Path> = safe_dirs.iter().map(SafePath::as_path).collect();

    if dry_run {
        let result = api::bulk_index_dry_run(&dir_refs, db_dir)?;
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else {
        let model_dir = api::resolve_model_dir(model);
        let start = Instant::now();
        let result = api::bulk_index(&dir_refs, db_dir, &model_dir, |i, total, path| {
            if i % 10 == 0 || i == total {
                eprintln!("[{i}/{total}] {}", path.display());
            }
        })?;
        let elapsed = start.elapsed().as_secs();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "total": result.total,
                "success": result.success,
                "fail": result.fail,
                "skip": result.skip,
                "elapsed_secs": elapsed,
            }))?
        );
    }
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn cmd_repack(db_dir: &Path) -> Result<()> {
    match store::repack_vectors(db_dir, DEFAULT_VECTOR_DIM) {
        Ok(res) => {
            println!(
                "{}",
                json!({
                    "status": "ok",
                    "vectors": res.vectors,
                    "saved_bytes": res.saved_bytes,
                    "saved_mb": format!("{:.1}", res.saved_bytes as f64 / 1024.0 / 1024.0),
                    "backup": db_dir.join("vectors.bin.bak").display().to_string(),
                })
            );
            Ok(())
        }
        Err(Error::AlreadyRepacked) => {
            println!(
                "{}",
                json!({"status": "skip", "reason": "already v2 format"})
            );
            Ok(())
        }
        Err(e) => Err(e),
    }
}

fn cmd_schema(command: Option<&str>, list: bool) -> Result<()> {
    if list || command.is_none() {
        let names = schema::list_schemas();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"schemas": names}))?
        );
        return Ok(());
    }
    if let Some(cmd) = command {
        let schema_val = schema::get_schema(cmd)
            .ok_or_else(|| Error::NotFound(format!("unknown command: {cmd}")))?;
        println!("{}", serde_json::to_string_pretty(&schema_val)?);
    }
    Ok(())
}

fn cmd_serve(
    mode: ServeMode,
    db_dir: PathBuf,
    model_dir: PathBuf,
    host: String,
    port: u16,
) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        match mode {
            ServeMode::All => {
                let db1 = db_dir.clone();
                let model1 = model_dir.clone();
                let http_handle =
                    tokio::spawn(
                        async move { crate::http::serve_http(db1, model1, &host, port).await },
                    );
                let mcp_handle =
                    tokio::spawn(async move { crate::mcp::serve_stdio(db_dir, model_dir).await });
                tokio::select! {
                    r = http_handle => r.map_err(|e| Error::Server(format!("http task: {e}")))??,
                    r = mcp_handle => r.map_err(|e| Error::Server(format!("mcp task: {e}")))??,
                }
                Ok(())
            }
            ServeMode::Mcp => crate::mcp::serve_stdio(db_dir, model_dir).await,
            ServeMode::Http => crate::http::serve_http(db_dir, model_dir, &host, port).await,
        }
    })
}

/// Processes a single filesystem event against an open [`Store`].
///
/// Returns `Ok(Some(WatchAction))` when a supported document was indexed or removed,
/// or `Ok(None)` when the event was ignored (unsupported extension, nonexistent create/modify,
/// or irrelevant event kind).
///
/// # Errors
///
/// Returns errors from database operations or document ingestion.
pub fn process_watch_event(
    path: &Path,
    event_kind: notify::EventKind,
    _db_dir: &Path,
    model: Option<&Path>,
    store: &mut Store,
) -> Result<Option<WatchAction>> {
    if SourceType::from_path(path).is_none() {
        return Ok(None);
    }
    let model_dir = api::resolve_model_dir(model);
    match event_kind {
        notify::EventKind::Create(_) | notify::EventKind::Modify(_) => {
            if path.exists() {
                let path_str = path.to_string_lossy().into_owned();
                if let Some((doc_id, _)) = store.get_document_by_path(&path_str)? {
                    store.delete_document(doc_id)?;
                }
                api::index_file_with_store(path, &model_dir, store)?;
                Ok(Some(WatchAction::Indexed))
            } else {
                Ok(None)
            }
        }
        notify::EventKind::Remove(_) => {
            let path_str = path.to_string_lossy().into_owned();
            if let Some((doc_id, _)) = store.get_document_by_path(&path_str)? {
                store.delete_document(doc_id)?;
                Ok(Some(WatchAction::Removed))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

async fn cmd_watch(dir: &Path, db_dir: &Path, model: Option<&Path>) -> Result<()> {
    use notify::RecursiveMode;
    use notify_debouncer_full::{DebounceEventResult, new_debouncer};

    let (tx, mut rx) = tokio::sync::mpsc::channel::<DebounceEventResult>(WATCH_CHANNEL_CAPACITY);

    let mut debouncer = new_debouncer(WATCH_DEBOUNCE, None, move |result: DebounceEventResult| {
        let _ = tx.blocking_send(result);
    })?;

    debouncer.watch(dir, RecursiveMode::Recursive)?;

    println!(
        "{}",
        json!({"status": "watching", "dir": dir.display().to_string()})
    );

    let db_dir_owned = db_dir.to_path_buf();
    let model_owned = model.map(Path::to_path_buf);

    loop {
        tokio::select! {
            Some(result) = rx.recv() => {
                match result {
                    Ok(events) => {
                        let batch: Vec<(PathBuf, notify::EventKind)> = events
                            .into_iter()
                            .flat_map(|ev| {
                                let kind = ev.event.kind;
                                ev.event.paths.into_iter().map(move |p| (p, kind))
                            })
                            .collect();

                        let db = db_dir_owned.clone();
                        let model_arg = model_owned.clone();

                        // Offload blocking SQLite/parsing/ONNX work off the async runtime.
                        let outcomes = tokio::task::spawn_blocking(move || -> Result<Vec<(PathBuf, Result<Option<WatchAction>>)>> {
                            let mut store = Store::open(&db)?;
                            let mut results = Vec::with_capacity(batch.len());
                            for (path, kind) in batch {
                                let outcome = process_watch_event(&path, kind, &db, model_arg.as_deref(), &mut store);
                                results.push((path, outcome));
                            }
                            Ok(results)
                        })
                        .await
                        .map_err(|e| Error::Server(format!("watch worker: {e}")))??;

                        for (path, outcome) in outcomes {
                            match outcome {
                                Ok(Some(action)) => {
                                    println!("{}", json!({
                                        "event": action,
                                        "path": path.display().to_string(),
                                    }));
                                }
                                Ok(None) => {}
                                Err(e) => eprintln!("watch error processing {}: {e}", path.display()),
                            }
                        }
                    }
                    Err(errors) => {
                        for e in errors {
                            eprintln!("watch error: {e}");
                        }
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                println!("{}", json!({"status": "stopped"}));
                break;
            }
        }
    }
    Ok(())
}

fn default_db_dir() -> PathBuf {
    api::dirs_home().join(".docindex")
}
