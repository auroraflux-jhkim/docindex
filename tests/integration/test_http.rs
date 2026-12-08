// DoD #6: HTTP API — GET /search + GET /info

use axum::body::Body;
use axum::http::StatusCode;
use tower::ServiceExt;

fn setup_router() -> (tempfile::TempDir, axum::Router) {
    let tmp = tempfile::TempDir::new().unwrap();
    let db_dir = tmp.path().to_path_buf();
    // Ensure store is initialized
    let _store = docindex::Store::open(&db_dir).unwrap();
    let model_dir = std::path::PathBuf::from("/nonexistent/model");
    let app = docindex::http::router(db_dir, model_dir);
    (tmp, app)
}

#[tokio::test]
async fn test_http_search_endpoint() {
    let (_tmp, app) = setup_router();
    let req = axum::http::Request::builder()
        .uri("/search?q=test&top=5")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1_000_000)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(json.get("query").is_some());
    assert!(json.get("results").is_some());
}

#[tokio::test]
async fn test_http_info_endpoint() {
    let (_tmp, app) = setup_router();
    let req = axum::http::Request::builder()
        .uri("/info")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1_000_000)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(json.get("documents").is_some());
    assert!(json.get("nodes").is_some());
    assert!(json.get("vectors").is_some());
}

#[tokio::test]
async fn test_http_search_with_strategy() {
    let (_tmp, app) = setup_router();
    let req = axum::http::Request::builder()
        .uri("/search?q=test&strategy=tree")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    // Should succeed even with tree strategy (returns empty results on empty index)
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn test_http_search_empty_query() {
    let (_tmp, app) = setup_router();
    let req = axum::http::Request::builder()
        .uri("/search?q=")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}
