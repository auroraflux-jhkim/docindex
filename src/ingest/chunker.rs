use crate::ingest::parser::DocumentTree;

#[derive(Debug, Clone)]
pub struct Chunk {
    pub content: String,
    pub start_offset: usize,
    pub end_offset: usize,
    pub heading_level: Option<u32>,
    pub heading_title: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Segment {
    pub title: Option<String>,
    pub content: String,
    pub level: u32,
    pub start_offset: usize,
    pub end_offset: usize,
}

pub struct Chunker {
    pub min_chunk_size: usize,
    pub alpha: f32,
    pub beta: f32,
    pub gamma: f32,
}

impl Chunker {
    pub fn new(min_chunk_size: usize) -> Self {
        Self {
            min_chunk_size,
            alpha: 0.7,
            beta: 0.3,
            gamma: 0.0,
        }
    }

    pub fn with_semantic(min_chunk_size: usize, gamma: f32) -> Self {
        Self {
            min_chunk_size,
            alpha: 0.5,
            beta: 0.2,
            gamma,
        }
    }

    pub fn chunk(&self, tree: &DocumentTree) -> Vec<Chunk> {
        let segments = collect_segments(tree);
        if segments.is_empty() {
            return vec![];
        }
        if segments.len() == 1 {
            let s = &segments[0];
            return vec![Chunk {
                content: s.content.clone(),
                start_offset: s.start_offset,
                end_offset: s.end_offset,
                heading_level: Some(s.level),
                heading_title: s.title.clone(),
            }];
        }

        let entropies = self.structural_entropy_with_embeddings(&segments, None);
        let split_points = detect_peaks(&entropies);

        let raw_chunks = split_at_points(&segments, &split_points);
        merge_small_chunks(raw_chunks, self.min_chunk_size)
    }

    pub fn chunk_with_embeddings(
        &self,
        tree: &DocumentTree,
        embeddings: Option<&[Vec<f32>]>,
    ) -> Vec<Chunk> {
        let segments = collect_segments(tree);
        if segments.is_empty() {
            return vec![];
        }
        if segments.len() == 1 {
            let s = &segments[0];
            return vec![Chunk {
                content: s.content.clone(),
                start_offset: s.start_offset,
                end_offset: s.end_offset,
                heading_level: Some(s.level),
                heading_title: s.title.clone(),
            }];
        }

        let entropies = self.structural_entropy_with_embeddings(&segments, embeddings);
        let split_points = detect_peaks(&entropies);

        let raw_chunks = split_at_points(&segments, &split_points);
        merge_small_chunks(raw_chunks, self.min_chunk_size)
    }

    pub fn structural_entropy(&self, segments: &[Segment]) -> Vec<f32> {
        self.structural_entropy_with_embeddings(segments, None)
    }

    pub fn structural_entropy_with_embeddings(
        &self,
        segments: &[Segment],
        embeddings: Option<&[Vec<f32>]>,
    ) -> Vec<f32> {
        let lengths: Vec<f32> = segments.iter().map(|s| s.content.len() as f32).collect();
        let mean_len = lengths.iter().sum::<f32>() / lengths.len() as f32;
        let variance =
            lengths.iter().map(|l| (l - mean_len).powi(2)).sum::<f32>() / lengths.len() as f32;
        let std_len = variance.sqrt().max(1.0);

        let n = segments.len();
        let mut entropies = vec![0.0f32; n];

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
            entropies[i] = self.alpha * w_heading + self.beta * w_length + self.gamma * w_semantic;
        }

        entropies
    }
}

fn compute_semantic_weight(i: usize, embeddings: Option<&[Vec<f32>]>) -> f32 {
    let embs = match embeddings {
        Some(e) if i > 0 && i < e.len() => e,
        _ => return 0.0,
    };
    1.0 - cosine_similarity(&embs[i - 1], &embs[i])
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a < 1e-10 || norm_b < 1e-10 {
        return 0.0;
    }
    (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
}

fn heading_weight(prev_level: u32, curr_level: u32) -> f32 {
    if prev_level == curr_level {
        0.0
    } else {
        let delta = (prev_level as i32 - curr_level as i32).unsigned_abs();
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

fn detect_peaks(entropies: &[f32]) -> Vec<usize> {
    if entropies.len() < 3 {
        return vec![];
    }
    let mean = entropies.iter().sum::<f32>() / entropies.len() as f32;
    let variance =
        entropies.iter().map(|e| (e - mean).powi(2)).sum::<f32>() / entropies.len() as f32;
    let std = variance.sqrt();
    let threshold = mean + 0.5 * std;

    let mut peaks = vec![];
    for i in 1..entropies.len() - 1 {
        if entropies[i] > threshold
            && entropies[i] > entropies[i - 1]
            && entropies[i] > entropies[i + 1]
        {
            peaks.push(i);
        }
    }
    // Also check edges: first and last
    if entropies[0] > threshold {
        peaks.insert(0, 0);
    }
    let last = entropies.len() - 1;
    if entropies[last] > threshold && !peaks.contains(&last) {
        peaks.push(last);
    }
    peaks.sort_unstable();
    peaks.dedup();
    peaks
}

fn split_at_points(segments: &[Segment], split_points: &[usize]) -> Vec<Chunk> {
    if split_points.is_empty() {
        let combined_content = segments
            .iter()
            .map(|s| s.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let start = segments.first().map(|s| s.start_offset).unwrap_or(0);
        let end = segments.last().map(|s| s.end_offset).unwrap_or(0);
        let first = segments.first();
        return vec![Chunk {
            content: combined_content,
            start_offset: start,
            end_offset: end,
            heading_level: first.map(|s| s.level),
            heading_title: first.and_then(|s| s.title.clone()),
        }];
    }

    let mut chunks = vec![];
    let mut group_start = 0usize;

    for &peak in split_points {
        if peak > group_start {
            let group = &segments[group_start..peak];
            chunks.push(segments_to_chunk(group));
        }
        group_start = peak;
    }
    // Remaining
    if group_start < segments.len() {
        chunks.push(segments_to_chunk(&segments[group_start..]));
    }

    chunks
}

fn segments_to_chunk(segments: &[Segment]) -> Chunk {
    let content = segments
        .iter()
        .map(|s| s.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let start = segments.first().map(|s| s.start_offset).unwrap_or(0);
    let end = segments.last().map(|s| s.end_offset).unwrap_or(0);
    let first = segments.first();
    Chunk {
        content,
        start_offset: start,
        end_offset: end,
        heading_level: first.map(|s| s.level),
        heading_title: first.and_then(|s| s.title.clone()),
    }
}

fn merge_small_chunks(mut chunks: Vec<Chunk>, min_size: usize) -> Vec<Chunk> {
    if chunks.is_empty() {
        return chunks;
    }
    let mut result: Vec<Chunk> = Vec::with_capacity(chunks.len());
    result.push(chunks.remove(0));

    for chunk in chunks {
        let is_small = chunk.content.len() < min_size;
        if is_small && !result.is_empty() {
            let prev = result.last_mut().unwrap();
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
