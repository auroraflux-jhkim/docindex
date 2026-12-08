//! Model Context Protocol (MCP) server exposing `search` and `info` tools over stdio.

use std::path::PathBuf;

use rmcp::{
    ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ServerCapabilities, ServerConfig},
    schemars, tool, tool_handler, tool_router,
};

use crate::api;
use crate::error::Error;
use crate::hardening::ValidatedQuery;
use crate::index::search::SearchStrategy;

/// Parameters accepted by the MCP `search` tool (also exported via `docindex schema search`).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct SearchParams {
    /// Search query text.
    #[schemars(description = "Search query text")]
    pub query: String,
    /// Maximum number of results (default: 5).
    #[schemars(description = "Maximum number of results (default: 5)")]
    pub top: Option<usize>,
    /// Search strategy: `collapsed` or `tree` (default: `collapsed`).
    #[schemars(description = "Search strategy: collapsed or tree (default: collapsed)")]
    pub strategy: Option<String>,
}

/// MCP server handler serving `docindex` tools.
#[derive(Debug, Clone)]
pub struct DocindexMcp {
    db_dir: PathBuf,
    model_dir: PathBuf,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl DocindexMcp {
    /// Creates a new [`DocindexMcp`] server backed by `db_dir` and `model_dir`.
    pub fn new(db_dir: PathBuf, model_dir: PathBuf) -> Self {
        Self {
            db_dir,
            model_dir,
            tool_router: Self::tool_router(),
        }
    }

    #[tool(description = "Search indexed documents by semantic similarity")]
    async fn search(&self, Parameters(params): Parameters<SearchParams>) -> String {
        let validated = match ValidatedQuery::new(params.query) {
            Ok(q) => q,
            Err(e) => return json_error(&e.to_string()),
        };

        let db = self.db_dir.clone();
        let model = self.model_dir.clone();
        let top = params.top.unwrap_or(5);
        let strategy = params
            .strategy
            .and_then(|s| s.parse::<SearchStrategy>().ok())
            .unwrap_or(SearchStrategy::Collapsed);

        match tokio::task::spawn_blocking(move || {
            api::search_query(&db, &model, validated.as_str(), top, strategy)
        })
        .await
        {
            Ok(Ok(results)) => serde_json::to_string(&results)
                .unwrap_or_else(|e| json_error(&format!("serialize: {e}"))),
            Ok(Err(e)) => json_error(&e.to_string()),
            Err(e) => json_error(&format!("spawn: {e}")),
        }
    }

    #[tool(description = "Show index statistics: document count, node count, vector count")]
    async fn info(&self) -> String {
        let db = self.db_dir.clone();
        match tokio::task::spawn_blocking(move || api::get_info(&db)).await {
            Ok(Ok(info)) => serde_json::to_string(&info)
                .unwrap_or_else(|e| json_error(&format!("serialize: {e}"))),
            Ok(Err(e)) => json_error(&e.to_string()),
            Err(e) => json_error(&format!("spawn: {e}")),
        }
    }
}

#[allow(clippy::unused_async_trait_impl)]
#[tool_handler(router = self.tool_router)]
impl ServerHandler for DocindexMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "docindex MCP server: search indexed documents and view index statistics".to_string(),
        )
    }
}

/// Runs the MCP server over standard input/output until the client disconnects.
///
/// # Errors
///
/// Returns [`Error::Server`] if the MCP transport or session terminates with an error.
pub async fn serve_stdio(db_dir: PathBuf, model_dir: PathBuf) -> crate::error::Result<()> {
    use rmcp::{ServiceExt, transport::stdio};

    let server = DocindexMcp::new(db_dir, model_dir);
    let service = server
        .serve(stdio())
        .await
        .map_err(|e| Error::Server(format!("mcp serve: {e}")))?;
    service
        .waiting()
        .await
        .map_err(|e| Error::Server(format!("mcp wait: {e}")))?;
    Ok(())
}

fn json_error(message: &str) -> String {
    serde_json::json!({"error": message}).to_string()
}
