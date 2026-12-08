use anyhow::Result;
use std::path::Path;

pub trait EmbedProvider: Send + Sync {
    fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;
    fn dim(&self) -> usize;
}

pub struct OrtProvider {
    session: ort::session::Session,
    tokenizer: tokenizers::Tokenizer,
}

impl OrtProvider {
    pub fn new(model_dir: &Path) -> Result<Self> {
        // Support both flat (model.onnx in root) and HF layout (onnx/model.onnx)
        let model_path = if model_dir.join("onnx/model.onnx").exists() {
            model_dir.join("onnx/model.onnx")
        } else {
            model_dir.join("model.onnx")
        };
        let tokenizer_path = model_dir.join("tokenizer.json");

        if !model_path.exists() {
            anyhow::bail!("model file not found: {}", model_path.display());
        }
        if !tokenizer_path.exists() {
            anyhow::bail!("tokenizer file not found: {}", tokenizer_path.display());
        }

        let session = ort::session::Session::builder()
            .map_err(|e| anyhow::anyhow!("session builder: {e}"))?
            .with_execution_providers([ort::execution_providers::CoreMLExecutionProvider::default(
            )
            .build()])
            .map_err(|e| anyhow::anyhow!("execution provider: {e}"))?
            .commit_from_file(&model_path)
            .map_err(|e| anyhow::anyhow!("model load: {e}"))?;

        let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("tokenizer load: {e}"))?;

        Ok(Self { session, tokenizer })
    }

    pub fn input_count(&self) -> usize {
        self.session.inputs().len()
    }
}

impl EmbedProvider for OrtProvider {
    fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let mut all_vectors = Vec::with_capacity(texts.len());
        let dim = 768usize;

        for text in texts {
            let encoding = self
                .tokenizer
                .encode(*text, true)
                .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;

            let input_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
            let attention_mask: Vec<i64> = encoding
                .get_attention_mask()
                .iter()
                .map(|&m| m as i64)
                .collect();
            let token_type_ids: Vec<i64> = vec![0i64; input_ids.len()];

            let seq_len = input_ids.len() as i64;

            let ids_tensor = ort::value::Tensor::from_array(([1i64, seq_len], input_ids))
                .map_err(|e| anyhow::anyhow!("tensor ids: {e}"))?;
            let mask_tensor = ort::value::Tensor::from_array(([1i64, seq_len], attention_mask))
                .map_err(|e| anyhow::anyhow!("tensor mask: {e}"))?;
            let type_tensor = ort::value::Tensor::from_array(([1i64, seq_len], token_type_ids))
                .map_err(|e| anyhow::anyhow!("tensor type: {e}"))?;

            let outputs = self
                .session
                .run(ort::inputs![
                    "input_ids" => ids_tensor,
                    "attention_mask" => mask_tensor,
                    "token_type_ids" => type_tensor,
                ])
                .map_err(|e| anyhow::anyhow!("session run: {e}"))?;

            // try_extract_tensor returns (&Shape, &[f32])
            let (_shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("extract tensor: {e}"))?;

            // For BERT-like models: output shape is [1, seq_len, 768]
            // CLS token is at index 0, so first 768 values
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
        768
    }
}

/// Trait for LLM summarization (used by RAPTOR cluster tree building).
pub trait SummarizeProvider: Send + Sync {
    fn summarize(&self, texts: &[&str]) -> Result<String>;
}

pub struct MlxProvider {
    base_url: String,
    client: reqwest::blocking::Client,
}

impl MlxProvider {
    pub fn new(base_url: &str) -> Self {
        Self {
            base_url: base_url.to_string(),
            client: reqwest::blocking::Client::new(),
        }
    }
}

impl Default for MlxProvider {
    fn default() -> Self {
        Self::new("http://localhost:11481")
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
            .map_err(|e| anyhow::anyhow!("mlx request: {e}"))?;

        let json: serde_json::Value = resp
            .json()
            .map_err(|e| anyhow::anyhow!("mlx response parse: {e}"))?;

        let content = json["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("mlx response missing content"))?
            .to_string();

        Ok(content)
    }
}
