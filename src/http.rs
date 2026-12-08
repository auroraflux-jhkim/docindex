//! Axum HTTP server exposing `GET /search` and `GET /info`.

use std::path::PathBuf;
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
};
use serde::{Deserialize, Serialize};

use crate::api::{self, InfoResult};
use crate::error::{Error, Result};
use crate::hardening::ValidatedQuery;
use crate::index::search::{SearchResult, SearchStrategy};

/// Shared configuration state for HTTP route handlers.
#[derive(Debug, Clone)]
pub struct AppState {
    /// Path to the `docindex` data directory (`index.db` + `vectors.bin`).
    pub db_dir: PathBuf,
    /// Path to the ONNX embedding model directory.
    pub model_dir: PathBuf,
}

/// Query string parameters accepted by `GET /search`.
#[derive(Debug, Deserialize)]
pub struct SearchQuery {
    /// Search query string (required, non-empty).
    pub q: Option<String>,
    /// Maximum number of results (default: `5`).
    pub top: Option<usize>,
    /// Search strategy (`"collapsed"` or `"tree"`, default: `"collapsed"`).
    pub strategy: Option<String>,
}

/// JSON response payload returned by `GET /search`.
#[derive(Debug, Serialize)]
pub struct SearchResponse {
    /// Echoed search query.
    pub query: String,
    /// Ranked search results.
    pub results: Vec<SearchResult>,
}

/// JSON error payload returned by HTTP error responses.
#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    /// Human-readable error message.
    pub error: String,
}

struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(ErrorResponse {
                error: self.message,
            }),
        )
            .into_response()
    }
}

/// Builds the Axum [`Router`] with `GET /search` and `GET /info`.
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
) -> std::result::Result<Json<SearchResponse>, ApiError> {
    let raw_query = match params.q {
        Some(q) if !q.is_empty() => q,
        _ => {
            return Err(ApiError::bad_request(
                "missing or empty query parameter 'q'",
            ));
        }
    };

    let validated =
        ValidatedQuery::new(raw_query).map_err(|e| ApiError::bad_request(e.to_string()))?;

    let top = params.top.unwrap_or(5);
    let strategy = params
        .strategy
        .and_then(|s| s.parse::<SearchStrategy>().ok())
        .unwrap_or(SearchStrategy::Collapsed);

    let db = state.db_dir.clone();
    let model = state.model_dir.clone();
    let query_text = validated.into_inner();
    let query_for_blocking = query_text.clone();

    let results = tokio::task::spawn_blocking(move || {
        api::search_query(&db, &model, &query_for_blocking, top, strategy)
    })
    .await
    .map_err(|e| ApiError::internal(format!("spawn: {e}")))?
    .map_err(|e| ApiError::internal(e.to_string()))?;

    Ok(Json(SearchResponse {
        query: query_text,
        results,
    }))
}

async fn handle_info(
    State(state): State<Arc<AppState>>,
) -> std::result::Result<Json<InfoResult>, ApiError> {
    let db = state.db_dir.clone();

    let info = tokio::task::spawn_blocking(move || api::get_info(&db))
        .await
        .map_err(|e| ApiError::internal(format!("spawn: {e}")))?
        .map_err(|e| ApiError::internal(e.to_string()))?;

    Ok(Json(info))
}

/// Starts the HTTP server on `host:port` with graceful shutdown on Ctrl-C.
///
/// # Errors
///
/// Returns [`Error::Io`] if binding the TCP listener fails or [`Error::Server`] if serving fails.
pub async fn serve_http(db_dir: PathBuf, model_dir: PathBuf, host: &str, port: u16) -> Result<()> {
    let app = router(db_dir, model_dir);
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    eprintln!("HTTP server listening on {}", listener.local_addr()?);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| Error::Server(format!("http serve: {e}")))?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}
