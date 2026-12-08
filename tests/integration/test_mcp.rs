// DoD #7: MCP server — search + info tool, stdio

use docindex::mcp::DocindexMcp;
use rmcp::{ClientHandler, ServerHandler, ServiceExt};

#[test]
fn test_mcp_search_tool() {
    let tmp = tempfile::TempDir::new().unwrap();
    let _store = docindex::Store::open(tmp.path()).unwrap();
    let server = DocindexMcp::new(
        tmp.path().to_path_buf(),
        std::path::PathBuf::from("/nonexistent/model"),
    );
    let info = server.get_info();
    assert!(
        info.capabilities.tools.is_some(),
        "MCP server should advertise tools capability"
    );
}

#[test]
fn test_mcp_info_tool() {
    let tmp = tempfile::TempDir::new().unwrap();
    let _store = docindex::Store::open(tmp.path()).unwrap();
    let server = DocindexMcp::new(
        tmp.path().to_path_buf(),
        std::path::PathBuf::from("/nonexistent/model"),
    );
    let info = server.get_info();
    assert!(info.instructions.is_some());
}

#[derive(Default, Clone)]
struct TestClient;
impl ClientHandler for TestClient {}

#[tokio::test]
async fn test_mcp_search_tool_with_params() {
    let tmp = tempfile::TempDir::new().unwrap();
    let _store = docindex::Store::open(tmp.path()).unwrap();
    let server = DocindexMcp::new(
        tmp.path().to_path_buf(),
        std::path::PathBuf::from("/nonexistent/model"),
    );

    // Use duplex transport for proper MCP protocol test
    let (server_transport, client_transport) = tokio::io::duplex(4096);

    let server_handle = tokio::spawn(async move {
        let service = server.serve(server_transport).await.unwrap();
        service.waiting().await.unwrap();
    });

    let client = TestClient;
    let client_service = client.serve(client_transport).await.unwrap();

    // List tools
    let tools = client_service.list_tools(None).await.unwrap();
    let tool_names: Vec<String> = tools.tools.iter().map(|t| t.name.to_string()).collect();
    assert!(
        tool_names.contains(&"search".to_string()),
        "should have search tool"
    );
    assert!(
        tool_names.contains(&"info".to_string()),
        "should have info tool"
    );

    // Call search tool
    let result = client_service
        .call_tool(
            rmcp::model::CallToolRequestParams::new("search").with_arguments(
                serde_json::json!({"query": "test", "top": 3})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
        )
        .await
        .unwrap();
    assert!(
        !result.is_error.unwrap_or(false),
        "search tool should not error"
    );

    client_service.cancel().await.unwrap();
    let _ = server_handle.await;
}
