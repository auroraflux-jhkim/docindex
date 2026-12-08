use clap::Parser;
use docindex::cli::{run, Cli};

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        let code = classify_error(&e);
        let json = serde_json::json!({"error": e.to_string(), "code": code});
        eprintln!(
            "{}",
            serde_json::to_string(&json).unwrap_or_else(|_| e.to_string())
        );
        std::process::exit(1);
    }
}

fn classify_error(e: &anyhow::Error) -> &'static str {
    let msg = e.to_string().to_lowercase();
    if msg.contains("no such file")
        || msg.contains("not found")
        || msg.contains("document not found")
    {
        "NOT_FOUND"
    } else if msg.contains("database") || msg.contains("sqlite") || msg.contains("db") {
        "DB_ERROR"
    } else if msg.contains("invalid") || msg.contains("query") || msg.contains("path traversal") {
        "VALIDATION_FAILED"
    } else {
        "INTERNAL_ERROR"
    }
}
