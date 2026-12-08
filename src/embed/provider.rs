//! Local embedding (`ort`) and summarization (`mlx_lm.server`) providers.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::error::{Error, Result};
use crate::types::DEFAULT_VECTOR_DIM;

/// Default base URL for a local `mlx_lm.server` instance.
pub const DEFAULT_MLX_URL: &str = "http://localhost:11481";

/// Default HTTP request timeout for [`MlxProvider`].
pub const DEFAULT_MLX_TIMEOUT: Duration = Duration::from_secs(60);

/// Trait for generating dense vector embeddings from text inputs.
pub trait EmbedProvider: Send + Sync {
    /// Embeds each text slice and returns one vector per input text.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Embed`] if tokenization or inference fails.
    fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;

    /// Returns the output embedding vector dimension.
    fn dim(&self) -> usize;
}

/// Local ONNX Runtime embedding provider (`nomic-embed-text-v1.5` compatible).
pub struct OrtProvider {
    session: ort::session::Session,
    tokenizer: tokenizers::Tokenizer,
}

impl OrtProvider {
    /// Resolves the ONNX model file path inside `model_dir` (supporting both `onnx/model.onnx`
    /// Hugging Face layout and flat `model.onnx` layout).
    pub fn resolve_model_path(model_dir: &Path) -> PathBuf {
        let hf_path = model_dir.join("onnx/model.onnx");
        if hf_path.exists() {
            hf_path
        } else {
            model_dir.join("model.onnx")
        }
    }

    /// Returns `true` if an ONNX model file exists in `model_dir`.
    pub fn model_exists(model_dir: &Path) -> bool {
        Self::resolve_model_path(model_dir).exists()
    }

    /// Loads an ONNX Runtime session and Hugging Face tokenizer from `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] if the model or tokenizer file does not exist, or
    /// [`Error::Embed`] if ONNX Runtime or tokenizer initialization fails.
    pub fn new(model_dir: &Path) -> Result<Self> {
        let model_path = Self::resolve_model_path(model_dir);
        let tokenizer_path = model_dir.join("tokenizer.json");

        if !model_path.exists() {
            return Err(Error::NotFound(format!(
                "model file not found: {}",
                model_path.display()
            )));
        }
        if !tokenizer_path.exists() {
            return Err(Error::NotFound(format!(
                "tokenizer file not found: {}",
                tokenizer_path.display()
            )));
        }

        let session = ort::session::Session::builder()
            .map_err(|e| Error::Embed(format!("session builder: {e}")))?
            .with_execution_providers([ort::execution_providers::CoreMLExecutionProvider::default(
            )
            .build()])
            .map_err(|e| Error::Embed(format!("execution provider: {e}")))?
            .commit_from_file(&model_path)
            .map_err(|e| Error::Embed(format!("model load: {e}")))?;

        let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| Error::Embed(format!("tokenizer load: {e}")))?;

        Ok(Self { session, tokenizer })
    }

    /// Returns the number of input tensors expected by the loaded ONNX model.
    pub fn input_count(&self) -> usize {
        self.session.inputs().len()
    }
}

impl EmbedProvider for OrtProvider {
    fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let mut all_vectors = Vec::with_capacity(texts.len());
        let dim = DEFAULT_VECTOR_DIM;

        for text in texts {
            let encoding = self
                .tokenizer
                .encode(*text, true)
                .map_err(|e| Error::Embed(format!("tokenize: {e}")))?;

            let input_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| i64::from(id)).collect();
            let attention_mask: Vec<i64> = encoding
                .get_attention_mask()
                .iter()
                .map(|&m| i64::from(m))
                .collect();
            let token_type_ids: Vec<i64> = vec![0i64; input_ids.len()];

            let seq_len = i64::try_from(input_ids.len())
                .map_err(|_| Error::Embed("sequence length exceeds i64".to_string()))?;

            let ids_tensor = ort::value::Tensor::from_array(([1i64, seq_len], input_ids))
                .map_err(|e| Error::Embed(format!("tensor ids: {e}")))?;
            let mask_tensor = ort::value::Tensor::from_array(([1i64, seq_len], attention_mask))
                .map_err(|e| Error::Embed(format!("tensor mask: {e}")))?;
            let type_tensor = ort::value::Tensor::from_array(([1i64, seq_len], token_type_ids))
                .map_err(|e| Error::Embed(format!("tensor type: {e}")))?;

            let outputs = self
                .session
                .run(ort::inputs![
                    "input_ids" => ids_tensor,
                    "attention_mask" => mask_tensor,
                    "token_type_ids" => type_tensor,
                ])
                .map_err(|e| Error::Embed(format!("session run: {e}")))?;

            let (_shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| Error::Embed(format!("extract tensor: {e}")))?;

            // For BERT-like models output shape is [1, seq_len, 768]; take the CLS token (index 0).
            let embedding = if data.len() >= dim {
                data[..dim].to_vec()
            } else {
                data.to_vec()
            };

            all_vectors.push(embedding);
        }

        Ok(all_vectors)
    }

    fn dim(&self) -> usize {
        DEFAULT_VECTOR_DIM
    }
}

/// Trait for LLM summarization used when building RAPTOR cluster summary trees.
pub trait SummarizeProvider: Send + Sync {
    /// Summarizes a cluster of passage texts into a single concise summary.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Summarize`] if the summarization backend fails.
    fn summarize(&self, texts: &[&str]) -> Result<String>;
}

/// Summarization provider backed by an OpenAI-compatible local `mlx_lm.server` endpoint.
pub struct MlxProvider {
    base_url: String,
    client: reqwest::blocking::Client,
}

impl MlxProvider {
    /// Creates a new [`MlxProvider`] targeting `base_url` with [`DEFAULT_MLX_TIMEOUT`].
    pub fn new(base_url: impl Into<String>) -> Self {
        let client = reqwest::blocking::Client::builder()
            .timeout(DEFAULT_MLX_TIMEOUT)
            .build()
            .unwrap_or_default();
        Self {
            base_url: base_url.into(),
            client,
        }
    }

    /// Creates a new [`MlxProvider`] with an explicit HTTP request `timeout`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Summarize`] if the HTTP client cannot be constructed.
    pub fn with_timeout(base_url: impl Into<String>, timeout: Duration) -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|e| Error::Summarize(format!("mlx client init: {e}")))?;
        Ok(Self {
            base_url: base_url.into(),
            client,
        })
    }
}

impl Default for MlxProvider {
    fn default() -> Self {
        Self::new(DEFAULT_MLX_URL)
    }
}

impl SummarizeProvider for MlxProvider {
    fn summarize(&self, texts: &[&str]) -> Result<String> {
        let context = texts.join("\n\n");
        let prompt = format!(
            "Write a summary of the following, including as many key details as possible: {context}"
        );

        let body = serde_json::json!({
            "model": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            "messages": [{"role": "user", "content": prompt}]
        });

        let resp = self
            .client
            .post(format!("{}/v1/chat/completions", self.base_url))
            .json(&body)
            .send()
            .map_err(|e| Error::Summarize(format!("mlx request: {e}")))?;

        let json: serde_json::Value = resp
            .json()
            .map_err(|e| Error::Summarize(format!("mlx response parse: {e}")))?;

        let summary = json["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| Error::Summarize("mlx response missing content".to_string()))?
            .to_string();

        Ok(summary)
    }
}
