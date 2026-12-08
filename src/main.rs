//! Binary entry point for the `docindex` CLI.

use clap::Parser;
use docindex::cli::{Cli, run};

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        let code = err.code();
        let payload = serde_json::json!({
            "error": err.to_string(),
            "code": code.as_str(),
        });
        eprintln!(
            "{}",
            serde_json::to_string(&payload).unwrap_or_else(|_| err.to_string())
        );
        std::process::exit(1);
    }
}
