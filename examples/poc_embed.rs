//! POC-1: Verify `ort` + `nomic-embed` ONNX loading and embedding.
//!
//! Checks:
//! 1. Execution provider registration in `ort` 2.0 RC
//! 2. `nomic-embed` ONNX model loading (<3s)
//! 3. 32-text batch embedding (<100ms/text)
//! 4. Determinism verification
//!
//! Run: `cargo run --example poc_embed -- <model_dir>`
//! Model download: `hf download nomic-ai/nomic-embed-text-v1.5 onnx/model.onnx tokenizer.json --local-dir ~/.docindex/models/nomic-embed-text-v1.5`

use std::path::PathBuf;
use std::time::Instant;

use docindex::{DEFAULT_VECTOR_DIM, EmbedProvider, OrtProvider};

fn main() -> docindex::Result<()> {
    let model_dir = std::env::args().nth(1).map_or_else(
        || {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            PathBuf::from(home).join(".docindex/models/nomic-embed-text-v1.5")
        },
        PathBuf::from,
    );

    println!("=== POC-1: ort + nomic-embed ONNX ===");
    println!("Model dir: {}", model_dir.display());

    let model_path = OrtProvider::resolve_model_path(&model_dir);
    let tokenizer_path = model_dir.join("tokenizer.json");

    if !model_path.exists() {
        eprintln!("ERROR: model.onnx not found at {}", model_path.display());
        eprintln!(
            "Download: hf download nomic-ai/nomic-embed-text-v1.5 onnx/model.onnx tokenizer.json --local-dir {}",
            model_dir.display()
        );
        std::process::exit(1);
    }
    if !tokenizer_path.exists() {
        eprintln!(
            "ERROR: tokenizer.json not found at {}",
            tokenizer_path.display()
        );
        std::process::exit(1);
    }

    // Test 1: Model loading
    println!("\n[1/4] Loading model...");
    let start = Instant::now();
    let mut provider = OrtProvider::new(&model_dir)?;
    let load_ms = start.elapsed().as_millis();
    println!(
        "  Loaded in {load_ms}ms (target: <3000ms) {}",
        if load_ms < 3000 { "PASS" } else { "FAIL" }
    );
    println!("  Inputs: {}", provider.input_count());
    println!("  Dimension: {}", provider.dim());

    // Test 2: Single embedding
    println!("\n[2/4] Single text embedding...");
    let start = Instant::now();
    let result = provider.embed(&[
        "The attention mechanism allows the model to focus on relevant parts of the input.",
    ])?;
    let single_ms = start.elapsed().as_millis();
    let first_vec = result.first().map_or(&[][..], Vec::as_slice);
    println!(
        "  Vector dim: {} (expected: {DEFAULT_VECTOR_DIM})",
        first_vec.len()
    );
    println!("  Time: {single_ms}ms");
    println!(
        "  First 5 values: {:?}",
        &first_vec[..5.min(first_vec.len())]
    );

    // Test 3: Batch embedding (32 texts)
    println!("\n[3/4] Batch embedding (32 texts)...");
    let texts: Vec<&str> = (0..32)
        .map(|i| match i % 4 {
            0 => "Recursive summarization improves retrieval quality.",
            1 => "GMM clustering with UMAP dimensionality reduction.",
            2 => "Entropy-based document partitioning without LLM.",
            _ => "Path relevance scoring with exponential moving average.",
        })
        .collect();

    let start = Instant::now();
    let batch_result = provider.embed(&texts)?;
    let batch_ms = start.elapsed().as_millis();
    println!("  Vectors: {} (expected: 32)", batch_result.len());
    println!(
        "  Time: {batch_ms}ms (target: <100ms per text) {}",
        if batch_ms < 3200 { "PASS" } else { "SLOW" }
    );

    // Test 4: Determinism check
    println!("\n[4/4] Determinism check...");
    let text = "Test determinism of embedding generation.";
    let v1 = provider.embed(&[text])?;
    let v2 = provider.embed(&[text])?;
    let diff: f32 = v1[0]
        .iter()
        .zip(v2[0].iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    println!(
        "  L1 diff: {diff} (expected: 0.0) {}",
        if diff == 0.0 { "PASS" } else { "FAIL" }
    );

    // Summary
    println!("\n=== Summary ===");
    println!("  Model load: {load_ms}ms");
    println!("  Single embed: {single_ms}ms");
    println!("  Batch (32): {batch_ms}ms");
    println!("  Deterministic: {}", diff == 0.0);
    println!("  Dimension: {}", provider.dim());

    let all_pass =
        load_ms < 3000 && batch_ms < 3200 && diff == 0.0 && provider.dim() == DEFAULT_VECTOR_DIM;
    if all_pass {
        println!("\n  POC-1: ALL PASS");
    } else {
        println!("\n  POC-1: SOME FAILURES — review above");
    }

    Ok(())
}
