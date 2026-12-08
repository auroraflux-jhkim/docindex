use std::path::PathBuf;

use rmcp::{
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ServerCapabilities, ServerConfig},
    schemars, tool, tool_handler, tool_router, ServerHandler,
};

use crate::api;
use crate::index::search::SearchStrategy;

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct SearchParams {
    #[schemars(description = "Search query text")]
    pub query: String,
    #[schemars(description = "Maximum number of results (default: 5)")]
    pub top: Option<usize>,
    #[schemars(description = "Search strategy: collapsed or tree (default: collapsed)")]
    pub strategy: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DocindexMcp {
    db_dir: PathBuf,
    model_dir: PathBuf,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl DocindexMcp {
    pub fn new(db_dir: PathBuf, model_dir: PathBuf) -> Self {
        Self {
            db_dir,
            model_dir,
            tool_router: Self::tool_router(),
        }
    }

    #[tool(description = "Search indexed documents by semantic similarity")]
    async fn search(&self, Parameters(params): Parameters<SearchParams>) -> String {
        if let Err(e) = crate::hardening::validate_query(&params.query) {
            return serde_json::json!({"error": e.to_string()}).to_string();
        }
        let db = self.db_dir.clone();
        let model = self.model_dir.clone();
        let top = params.top.unwrap_or(5);
        let strategy = params
            .strategy
            .and_then(|s| s.parse::<SearchStrategy>().ok())
            .unwrap_or(SearchStrategy::Collapsed);

        match tokio::task::spawn_blocking(move || {
            api::search_query(&db, &model, &params.query, top, strategy)
        })
        .await
        {
            Ok(Ok(results)) => serde_json::to_string(&results).unwrap_or_else(|e| {
                serde_json::json!({"error": format!("serialize: {e}")}).to_string()
            }),
            Ok(Err(e)) => serde_json::json!({"error": e.to_string()}).to_string(),
            Err(e) => serde_json::json!({"error": format!("spawn: {e}")}).to_string(),
        }
    }

    #[tool(description = "Show index statistics: document count, node count, vector count")]
    async fn info(&self) -> String {
        let db = self.db_dir.clone();
        match tokio::task::spawn_blocking(move || api::get_info(&db)).await {
            Ok(Ok(info)) => serde_json::to_string(&info).unwrap_or_else(|e| {
                serde_json::json!({"error": format!("serialize: {e}")}).to_string()
            }),
            Ok(Err(e)) => serde_json::json!({"error": e.to_string()}).to_string(),
            Err(e) => serde_json::json!({"error": format!("spawn: {e}")}).to_string(),
        }
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for DocindexMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "docindex MCP server: search indexed documents and view index statistics".to_string(),
        )
    }
}

pub async fn serve_stdio(db_dir: PathBuf, model_dir: PathBuf) -> anyhow::Result<()> {
    use rmcp::{transport::stdio, ServiceExt};

    let server = DocindexMcp::new(db_dir, model_dir);
    let service = server.serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
