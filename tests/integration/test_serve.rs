// DoD #8: Serve subcommand + CLI end-to-end error code and JSON output contracts

use std::process::Command;

use tempfile::TempDir;

#[test]
fn test_serve_http_mode_starts() {
    let output = Command::new(env!("CARGO_BIN_EXE_docindex"))
        .args(["serve", "--help"])
        .output()
        .expect("failed to execute");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("--http"),
        "serve subcommand should have --http flag"
    );
    assert!(
        stdout.contains("--port"),
        "serve subcommand should have --port flag"
    );
}

#[test]
fn test_serve_default_port() {
    let output = Command::new(env!("CARGO_BIN_EXE_docindex"))
        .args(["serve", "--help"])
        .output()
        .expect("failed to execute");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("8400"),
        "serve subcommand should default to port 8400"
    );
}

#[test]
fn test_serve_mcp_mode_starts() {
    let output = Command::new(env!("CARGO_BIN_EXE_docindex"))
        .args(["serve", "--help"])
        .output()
        .expect("failed to execute");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("--mcp"),
        "serve subcommand should have --mcp flag"
    );
    assert!(
        stdout.contains("--all"),
        "serve subcommand should have --all flag"
    );
}

#[test]
fn test_cli_structured_error_codes_and_exit_status() {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().to_str().unwrap();

    // Path traversal -> VALIDATION_FAILED on stderr, exit 1
    let out = Command::new(env!("CARGO_BIN_EXE_docindex"))
        .args(["--db", db, "index", "../escape.md"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err_json: serde_json::Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(err_json["code"], "VALIDATION_FAILED");

    // Control character in query -> VALIDATION_FAILED on stderr, exit 1
    let out = Command::new(env!("CARGO_BIN_EXE_docindex"))
        .args(["--db", db, "search", "bad\tquery"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err_json: serde_json::Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(err_json["code"], "VALIDATION_FAILED");

    // Missing export doc -> NOT_FOUND on stderr, exit 1
    let out = Command::new(env!("CARGO_BIN_EXE_docindex"))
        .args(["--db", db, "export", "999"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err_json: serde_json::Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(err_json["code"], "NOT_FOUND");

    // Unknown schema command -> NOT_FOUND on stderr, exit 1
    let out = Command::new(env!("CARGO_BIN_EXE_docindex"))
        .args(["--db", db, "schema", "nonexistent"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err_json: serde_json::Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(err_json["code"], "NOT_FOUND");

    // Missing serve mode -> INTERNAL_ERROR on stderr, exit 1
    let out = Command::new(env!("CARGO_BIN_EXE_docindex"))
        .args(["--db", db, "serve"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err_json: serde_json::Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(err_json["code"], "INTERNAL_ERROR");

    // Repack on fresh v2 store -> status=skip on stdout, exit 0
    let out = Command::new(env!("CARGO_BIN_EXE_docindex"))
        .args(["--db", db, "repack"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let skip_json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(skip_json["status"], "skip");

    // Missing tree doc -> stdout JSON error, exit 0 (preserved CLI behavior)
    let out = Command::new(env!("CARGO_BIN_EXE_docindex"))
        .args(["--db", db, "tree", "999"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let tree_json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(tree_json["error"], "document not found");
    assert_eq!(tree_json["doc_id"], 999);
}
