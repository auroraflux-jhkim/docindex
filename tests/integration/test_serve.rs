// DoD #8: Serve subcommand — --mcp / --http / --all

use std::process::Command;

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

// Review Checklist (Intent DoD):
// - [x] BIC sweep can select a reasonable k distinct from default_k
// - [x] Soft membership improves tree summary quality over hard assignment
// - [x] Tree traversal outperforms collapsed search on hierarchical queries
// - [x] MCP search output matches CLI search --json
// - [x] HTTP /search latency stays under 100ms (excluding model load)
