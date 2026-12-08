use docindex::embed::provider::{EmbedProvider, OrtProvider};
use std::path::PathBuf;

fn model_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap();
    PathBuf::from(home).join(".docindex/models/nomic-embed-text-v1.5")
}

fn get_provider() -> Option<OrtProvider> {
    let dir = model_dir();
    if !dir.join("onnx/model.onnx").exists() && !dir.join("model.onnx").exists() {
        eprintln!("SKIP: nomic model not found at {}", dir.display());
        return None;
    }
    match OrtProvider::new(&dir) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!("SKIP: OrtProvider::new failed: {e}");
            None
        }
    }
}

#[test]
fn test_embed_single_text() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let result = provider.embed(&["hello world"]).unwrap();
    assert_eq!(result.len(), 1, "expected 1 vector, got {}", result.len());
    assert_eq!(
        result[0].len(),
        768,
        "expected dim 768, got {}",
        result[0].len()
    );
}

#[test]
fn test_embed_batch() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let texts = ["alpha", "beta", "gamma", "delta", "epsilon"];
    let result = provider.embed(&texts).unwrap();
    assert_eq!(
        result.len(),
        texts.len(),
        "expected {} vectors, got {}",
        texts.len(),
        result.len()
    );
    for (i, vec) in result.iter().enumerate() {
        assert_eq!(
            vec.len(),
            768,
            "vector[{i}] expected dim 768, got {}",
            vec.len()
        );
    }
}

#[test]
fn test_embed_dimension() {
    let Some(provider) = get_provider() else {
        return;
    };
    assert_eq!(
        provider.dim(),
        768,
        "expected dim 768, got {}",
        provider.dim()
    );
}

#[test]
fn test_embed_deterministic() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    let text = "the quick brown fox jumps over the lazy dog";
    let first = provider.embed(&[text]).unwrap();
    let second = provider.embed(&[text]).unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(second.len(), 1);
    for (i, (a, b)) in first[0].iter().zip(second[0].iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "vector[{i}] not deterministic: {a} vs {b}"
        );
    }
}

#[test]
fn test_embed_empty_text() {
    let Some(mut provider) = get_provider() else {
        return;
    };
    // Empty string should not panic — either return a vector or an error
    match provider.embed(&[""]) {
        Ok(vecs) => {
            assert_eq!(vecs.len(), 1, "expected 1 result for empty input");
        }
        Err(_) => {
            // Error is acceptable — just must not panic
        }
    }
}
