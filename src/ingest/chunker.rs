//! S2-Entropy structural and semantic document chunking.

use crate::index::search::cosine_similarity;
use crate::ingest::parser::DocumentTree;

/// A contiguous chunk of document text produced by [`Chunker`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Chunk {
    /// Combined chunk text.
    pub content: String,
    /// Starting byte offset in the source document.
    pub start_offset: usize,
    /// Ending byte offset in the source document.
    pub end_offset: usize,
    /// Heading level of the first segment in this chunk, if available.
    pub heading_level: Option<u32>,
    /// Heading title of the first segment in this chunk, if available.
    pub heading_title: Option<String>,
}

/// An intermediate document segment extracted from a [`DocumentTree`] node.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Segment {
    /// Optional heading title.
    pub title: Option<String>,
    /// Segment body text.
    pub content: String,
    /// Heading depth (`>= 1`).
    pub level: u32,
    /// Starting byte offset.
    pub start_offset: usize,
    /// Ending byte offset.
    pub end_offset: usize,
}

impl Segment {
    /// Creates a new [`Segment`].
    pub fn new(
        title: Option<String>,
        content: impl Into<String>,
        level: u32,
        start_offset: usize,
        end_offset: usize,
    ) -> Self {
        Self {
            title,
            content: content.into(),
            level,
            start_offset,
            end_offset,
        }
    }
}

/// Splits a [`DocumentTree`] into chunks at structural and optional semantic entropy peaks.
///
/// # Examples
///
/// ```
/// use docindex::{Chunker, MarkdownParser};
///
/// let tree = MarkdownParser::parse("# Section 1\n\nBody text here.\n").unwrap();
/// let chunks = Chunker::new(50).chunk(&tree);
/// assert_eq!(chunks.len(), 1);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Chunker {
    /// Minimum chunk length in bytes below which a chunk is merged into the preceding chunk.
    pub min_chunk_size: usize,
    /// Weight for heading-level transition entropy.
    pub alpha: f32,
    /// Weight for segment-length deviation entropy.
    pub beta: f32,
    /// Weight for embedding cosine discontinuity (`0.0` disables semantic weighting).
    pub gamma: f32,
}

impl Chunker {
    /// Creates a structural-only chunker (`alpha = 0.7`, `beta = 0.3`, `gamma = 0.0`).
    pub const fn new(min_chunk_size: usize) -> Self {
        Self {
            min_chunk_size,
            alpha: 0.7,
            beta: 0.3,
            gamma: 0.0,
        }
    }

    /// Creates a hybrid structural + semantic chunker (`alpha = 0.5`, `beta = 0.2`, `gamma`).
    pub const fn with_semantic(min_chunk_size: usize, gamma: f32) -> Self {
        Self {
            min_chunk_size,
            alpha: 0.5,
            beta: 0.2,
            gamma,
        }
    }

    /// Splits `tree` into chunks using structural entropy only.
    pub fn chunk(&self, tree: &DocumentTree) -> Vec<Chunk> {
        self.chunk_with_embeddings(tree, None)
    }

    /// Splits `tree` into chunks using structural entropy and optional per-segment embeddings.
    pub fn chunk_with_embeddings(
        &self,
        tree: &DocumentTree,
        embeddings: Option<&[Vec<f32>]>,
    ) -> Vec<Chunk> {
        let segments = collect_segments(tree);
        if segments.is_empty() {
            return Vec::new();
        }
        if segments.len() == 1 {
            return vec![segments_to_chunk(&segments)];
        }

        let entropies = self.structural_entropy_with_embeddings(&segments, embeddings);
        let split_points = detect_peaks(&entropies);

        let raw_chunks = split_at_points(&segments, &split_points);
        merge_small_chunks(raw_chunks, self.min_chunk_size)
    }

    /// Computes structural boundary entropy for each segment in `segments`.
    pub fn structural_entropy(&self, segments: &[Segment]) -> Vec<f32> {
        self.structural_entropy_with_embeddings(segments, None)
    }

    /// Computes combined structural and (when `gamma > 0.0` and `embeddings` are provided)
    /// semantic boundary entropy for each segment in `segments`.
    #[allow(clippy::cast_precision_loss)]
    pub fn structural_entropy_with_embeddings(
        &self,
        segments: &[Segment],
        embeddings: Option<&[Vec<f32>]>,
    ) -> Vec<f32> {
        if segments.is_empty() {
            return Vec::new();
        }

        let n = segments.len();
        let n_f32 = n as f32;
        let lengths: Vec<f32> = segments.iter().map(|s| s.content.len() as f32).collect();
        let mean_len = lengths.iter().sum::<f32>() / n_f32;
        let variance = lengths.iter().map(|l| (l - mean_len).powi(2)).sum::<f32>() / n_f32;
        let std_len = variance.sqrt().max(1.0);

        let mut entropies = Vec::with_capacity(n);
        for i in 0..n {
            let w_heading = if i == 0 {
                0.0
            } else {
                heading_weight(segments[i - 1].level, segments[i].level)
            };
            let w_length = (lengths[i] - mean_len).abs() / std_len;
            let w_semantic = if self.gamma > 0.0 {
                compute_semantic_weight(i, embeddings)
            } else {
                0.0
            };
            entropies.push(self.alpha * w_heading + self.beta * w_length + self.gamma * w_semantic);
        }

        entropies
    }
}

fn compute_semantic_weight(i: usize, embeddings: Option<&[Vec<f32>]>) -> f32 {
    let Some(embs) = embeddings else {
        return 0.0;
    };
    if i == 0 || i >= embs.len() {
        return 0.0;
    }
    1.0 - cosine_similarity(&embs[i - 1], &embs[i]).clamp(-1.0, 1.0)
}

#[allow(clippy::cast_precision_loss)]
fn heading_weight(prev_level: u32, curr_level: u32) -> f32 {
    if prev_level == curr_level {
        0.0
    } else {
        let delta = prev_level.abs_diff(curr_level);
        (delta as f32 / 6.0).min(1.0)
    }
}

fn collect_segments(tree: &DocumentTree) -> Vec<Segment> {
    tree.nodes
        .iter()
        .filter(|n| n.level >= 1)
        .map(|n| Segment {
            title: n.title.clone(),
            content: n.content.clone(),
            level: n.level,
            start_offset: n.start_offset,
            end_offset: n.end_offset,
        })
        .collect()
}

#[allow(clippy::cast_precision_loss)]
fn detect_peaks(entropies: &[f32]) -> Vec<usize> {
    if entropies.len() < 3 {
        return Vec::new();
    }
    let n = entropies.len() as f32;
    let mean = entropies.iter().sum::<f32>() / n;
    let variance = entropies.iter().map(|e| (e - mean).powi(2)).sum::<f32>() / n;
    let threshold = mean + 0.5 * variance.sqrt();

    let mut peaks = Vec::new();
    if entropies[0] > threshold {
        peaks.push(0);
    }
    for i in 1..(entropies.len() - 1) {
        if entropies[i] > threshold
            && entropies[i] > entropies[i - 1]
            && entropies[i] > entropies[i + 1]
        {
            peaks.push(i);
        }
    }
    let last = entropies.len() - 1;
    if entropies[last] > threshold {
        peaks.push(last);
    }
    peaks
}

fn split_at_points(segments: &[Segment], split_points: &[usize]) -> Vec<Chunk> {
    if split_points.is_empty() {
        return vec![segments_to_chunk(segments)];
    }

    let mut chunks = Vec::with_capacity(split_points.len() + 1);
    let mut group_start = 0usize;

    for &peak in split_points {
        if peak > group_start {
            chunks.push(segments_to_chunk(&segments[group_start..peak]));
        }
        group_start = peak;
    }
    if group_start < segments.len() {
        chunks.push(segments_to_chunk(&segments[group_start..]));
    }

    chunks
}

fn segments_to_chunk(segments: &[Segment]) -> Chunk {
    let total_len: usize = segments.iter().map(|s| s.content.len()).sum::<usize>()
        + segments.len().saturating_sub(1) * 2;
    let mut content = String::with_capacity(total_len);
    for (idx, seg) in segments.iter().enumerate() {
        if idx > 0 {
            content.push_str("\n\n");
        }
        content.push_str(&seg.content);
    }

    let first = segments.first();
    Chunk {
        content,
        start_offset: first.map_or(0, |s| s.start_offset),
        end_offset: segments.last().map_or(0, |s| s.end_offset),
        heading_level: first.map(|s| s.level),
        heading_title: first.and_then(|s| s.title.clone()),
    }
}

fn merge_small_chunks(chunks: Vec<Chunk>, min_size: usize) -> Vec<Chunk> {
    let mut iter = chunks.into_iter();
    let Some(first) = iter.next() else {
        return Vec::new();
    };

    let mut result = Vec::with_capacity(iter.len() + 1);
    result.push(first);

    for chunk in iter {
        if chunk.content.len() < min_size
            && let Some(prev) = result.last_mut()
        {
            if !prev.content.is_empty() {
                prev.content.push_str("\n\n");
            }
            prev.content.push_str(&chunk.content);
            prev.end_offset = chunk.end_offset;
        } else {
            result.push(chunk);
        }
    }

    result
}
