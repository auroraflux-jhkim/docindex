use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::IntoResponse,
    routing::get,
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;

use crate::api;
use crate::hardening;
use crate::index::search::{SearchResult, SearchStrategy};

#[derive(Clone)]
pub struct AppState {
    pub db_dir: PathBuf,
    pub model_dir: PathBuf,
}

#[derive(Debug, Deserialize)]
pub struct SearchQuery {
    pub q: Option<String>,
    pub top: Option<usize>,
    pub strategy: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct SearchResponse {
    pub query: String,
    pub results: Vec<SearchResult>,
}

#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: String,
}

pub fn router(db_dir: PathBuf, model_dir: PathBuf) -> Router {
    let state = Arc::new(AppState { db_dir, model_dir });
    Router::new()
        .route("/search", get(handle_search))
        .route("/info", get(handle_info))
        .with_state(state)
}

async fn handle_search(
    State(state): State<Arc<AppState>>,
    Query(params): Query<SearchQuery>,
) -> impl IntoResponse {
    let query = match params.q {
        Some(q) if !q.is_empty() => q,
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": "missing or empty query parameter 'q'"})),
            );
        }
    };

    if let Err(e) = hardening::validate_query(&query) {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": e.to_string()})),
        );
    }

    let top = params.top.unwrap_or(5);
    let strategy = params
        .strategy
        .and_then(|s| s.parse::<SearchStrategy>().ok())
        .unwrap_or(SearchStrategy::Collapsed);

    let db = state.db_dir.clone();
    let model = state.model_dir.clone();
    let q = query.clone();

    match tokio::task::spawn_blocking(move || api::search_query(&db, &model, &q, top, strategy))
        .await
    {
        Ok(Ok(results)) => (
            StatusCode::OK,
            Json(serde_json::json!(SearchResponse { query, results })),
        ),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!(ErrorResponse {
                error: e.to_string()
            })),
        ),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!(ErrorResponse {
                error: format!("spawn: {e}")
            })),
        ),
    }
}

async fn handle_info(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let db = state.db_dir.clone();

    match tokio::task::spawn_blocking(move || api::get_info(&db)).await {
        Ok(Ok(info)) => (StatusCode::OK, Json(serde_json::to_value(&info).unwrap())),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        ),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("spawn: {e}")})),
        ),
    }
}

pub async fn serve_http(
    db_dir: PathBuf,
    model_dir: PathBuf,
    host: &str,
    port: u16,
) -> anyhow::Result<()> {
    let app = router(db_dir, model_dir);
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    eprintln!("HTTP server listening on {}", listener.local_addr()?);
    axum::serve(listener, app).await?;
    Ok(())
}
