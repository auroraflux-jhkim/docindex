use anyhow::Result;
use clap::{Parser, Subcommand};
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;

use crate::api;
use crate::hardening;
use crate::index::search::SearchStrategy;
use crate::schema;
use crate::store::Store;

pub fn cli_error(msg: &str, code: &str) -> ! {
    let json = serde_json::to_string(&json!({"error": msg, "code": code}))
        .unwrap_or_else(|_| format!("{{\"error\":\"{msg}\",\"code\":\"{code}\"}}"));
    eprintln!("{json}");
    std::process::exit(1);
}

#[derive(Parser)]
#[command(name = "docindex", version, about = "Lightweight document indexer")]
pub struct Cli {
    /// Path to the docindex data directory
    #[arg(long, global = true)]
    pub db: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Commands,
}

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

pub fn run(cli: Cli) -> Result<()> {
    let db_dir = cli.db.clone().unwrap_or_else(default_db_dir);

    match cli.command {
        Commands::Index { path, model } => {
            if let Err(e) = hardening::validate_path(&path) {
                cli_error(&e.to_string(), "VALIDATION_FAILED");
            }
            let start = Instant::now();
            let model_dir = api::resolve_model_dir(model.as_deref());
            let result = api::index_file(&path, &db_dir, &model_dir)?;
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
        Commands::Search {
            query,
            top,
            model,
            json: output_json,
        } => {
            if let Err(e) = hardening::validate_query(&query) {
                cli_error(&e.to_string(), "VALIDATION_FAILED");
            }
            let model_dir = api::resolve_model_dir(model.as_deref());
            let results =
                api::search_query(&db_dir, &model_dir, &query, top, SearchStrategy::Collapsed)?;
            if output_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "query": query,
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
                        "query": query,
                        "results": simple,
                    }))?
                );
            }
            Ok(())
        }
        Commands::Tree { doc_id, depth } => {
            let store = Store::open(&db_dir)?;
            let nodes = store.get_tree(doc_id)?;
            if nodes.is_empty() {
                println!(
                    "{}",
                    json!({ "error": "document not found", "doc_id": doc_id })
                );
                return Ok(());
            }
            let tree_json = api::build_tree_json(&nodes, None, depth.unwrap_or(usize::MAX), 0);
            println!("{}", serde_json::to_string_pretty(&tree_json)?);
            Ok(())
        }
        Commands::Info => {
            let result = api::get_info(&db_dir)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::to_value(&result)?)?
            );
            Ok(())
        }
        Commands::Sync {
            dir,
            model,
            dry_run,
        } => {
            if let Err(e) = hardening::validate_path(&dir) {
                cli_error(&e.to_string(), "VALIDATION_FAILED");
            }
            if dry_run {
                let result = api::sync_dir_dry_run(&dir, &db_dir)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::to_value(&result)?)?
                );
            } else {
                let model_dir = api::resolve_model_dir(model.as_deref());
                let result = api::sync_dir(&dir, &db_dir, &model_dir)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "synced": result.synced,
                        "deleted": result.deleted,
                        "unchanged": result.unchanged,
                    }))?
                );
            }
            Ok(())
        }
        Commands::Export { doc_id } => {
            let tree_json = api::export_tree(doc_id, &db_dir)?;
            println!("{}", serde_json::to_string_pretty(&tree_json)?);
            Ok(())
        }
        Commands::Watch { dir, model } => {
            if let Err(e) = hardening::validate_path(&dir) {
                cli_error(&e.to_string(), "VALIDATION_FAILED");
            }
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(cmd_watch(&dir, &db_dir, model.as_deref()))
        }
        Commands::Bulk {
            dirs,
            model,
            dry_run,
        } => {
            for dir in &dirs {
                if let Err(e) = hardening::validate_path(dir) {
                    cli_error(&e.to_string(), "VALIDATION_FAILED");
                }
            }
            let dir_refs: Vec<&std::path::Path> = dirs.iter().map(|d| d.as_path()).collect();
            if dry_run {
                let result = api::bulk_index_dry_run(&dir_refs, &db_dir)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::to_value(&result)?)?
                );
            } else {
                let model_dir = api::resolve_model_dir(model.as_deref());
                let start = Instant::now();
                let result = api::bulk_index(&dir_refs, &db_dir, &model_dir, |i, total, path| {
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
        Commands::Repack => {
            use crate::store;
            let dim = 768usize;
            match store::repack_vectors(&db_dir, dim) {
                Ok((count, saved)) => {
                    println!(
                        "{}",
                        json!({
                            "status": "ok",
                            "vectors": count,
                            "saved_bytes": saved,
                            "saved_mb": format!("{:.1}", saved as f64 / 1024.0 / 1024.0),
                            "backup": db_dir.join("vectors.bin.bak").display().to_string()
                        })
                    );
                }
                Err(e) => {
                    let msg = e.to_string();
                    if msg.contains("already v2") {
                        println!(
                            "{}",
                            json!({"status": "skip", "reason": "already v2 format"})
                        );
                    } else {
                        return Err(e);
                    }
                }
            }
            Ok(())
        }
        Commands::Schema { command, list } => {
            if list {
                let names = schema::list_schemas();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({"schemas": names}))?
                );
            } else if let Some(cmd) = command {
                match schema::get_schema(&cmd) {
                    Some(s) => println!("{}", serde_json::to_string_pretty(&s)?),
                    None => cli_error(&format!("unknown command: {cmd}"), "NOT_FOUND"),
                }
            } else {
                let names = schema::list_schemas();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({"schemas": names}))?
                );
            }
            Ok(())
        }
        Commands::Serve {
            mcp,
            http,
            all,
            host,
            port,
            model,
        } => {
            if !mcp && !http && !all {
                anyhow::bail!(
                    "specify --mcp, --http, or --all. Run `docindex serve --help` for usage."
                );
            }
            let model_dir = api::resolve_model_dir(model.as_deref());
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(async move {
                if all || (mcp && http) {
                    let db1 = db_dir.clone();
                    let model1 = model_dir.clone();
                    let http_handle = tokio::spawn(async move {
                        crate::http::serve_http(db1, model1, &host, port).await
                    });
                    let mcp_handle =
                        tokio::spawn(
                            async move { crate::mcp::serve_stdio(db_dir, model_dir).await },
                        );
                    tokio::select! {
                        r = http_handle => r??,
                        r = mcp_handle => r??,
                    }
                } else if mcp {
                    crate::mcp::serve_stdio(db_dir, model_dir).await?;
                } else {
                    crate::http::serve_http(db_dir, model_dir, &host, port).await?;
                }
                Ok(())
            })
        }
    }
}

fn is_target_extension(path: &std::path::Path) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    ext == "md" || ext == "markdown" || ext == "pdf"
}

/// Process a single file system event (pub for testing)
pub fn process_watch_event(
    path: &std::path::Path,
    event_kind: notify::EventKind,
    _db_dir: &std::path::Path,
    model: Option<&std::path::Path>,
    store: &mut Store,
) -> Result<Option<String>> {
    if !is_target_extension(path) {
        return Ok(None);
    }
    let model_dir = api::resolve_model_dir(model);
    match event_kind {
        notify::EventKind::Create(_) | notify::EventKind::Modify(_) => {
            if path.exists() {
                let path_str = path.to_string_lossy().to_string();
                if let Some((doc_id, _)) = store.get_document_by_path(&path_str)? {
                    store.delete_document(doc_id)?;
                }
                api::index_file_with_store(path, &model_dir, store)?;
                Ok(Some("indexed".to_string()))
            } else {
                Ok(None)
            }
        }
        notify::EventKind::Remove(_) => {
            let path_str = path.to_string_lossy().to_string();
            if let Some((doc_id, _)) = store.get_document_by_path(&path_str)? {
                store.delete_document(doc_id)?;
                Ok(Some("removed".to_string()))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

async fn cmd_watch(
    dir: &std::path::Path,
    db_dir: &std::path::Path,
    model: Option<&std::path::Path>,
) -> Result<()> {
    use notify::RecursiveMode;
    use notify_debouncer_full::{new_debouncer, DebounceEventResult};
    use std::time::Duration;

    let (tx, mut rx) = tokio::sync::mpsc::channel::<DebounceEventResult>(100);

    let mut debouncer = new_debouncer(
        Duration::from_millis(500),
        None,
        move |result: DebounceEventResult| {
            let _ = tx.blocking_send(result);
        },
    )?;

    debouncer.watch(dir, RecursiveMode::Recursive)?;

    println!(
        "{}",
        json!({"status": "watching", "dir": dir.display().to_string()})
    );

    loop {
        tokio::select! {
            Some(result) = rx.recv() => {
                match result {
                    Ok(events) => {
                        let mut store = Store::open(db_dir)?;
                        for event in &events {
                            for path in &event.paths {
                                match process_watch_event(path, event.kind, db_dir, model, &mut store) {
                                    Ok(Some(action)) => {
                                        println!("{}", json!({
                                            "event": action,
                                            "path": path.display().to_string()
                                        }));
                                    }
                                    Ok(None) => {}
                                    Err(e) => eprintln!("watch error processing {}: {e}", path.display()),
                                }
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
