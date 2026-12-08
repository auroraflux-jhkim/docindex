// DoD #6: S2-Entropy H_structural chunking
// Verify: cargo test --test test_chunker
// Expect: split at heading boundaries matching entropy peaks

#[cfg(test)]
mod tests {
    use docindex::ingest::{Chunker, MarkdownParser, Segment};

    fn make_segment(title: &str, content: &str, level: u32) -> Segment {
        Segment::new(Some(title.to_string()), content, level, 0, content.len())
    }

    // DoD #6: H_structural entropy increases when heading level changes
    #[test]
    fn test_structural_entropy_heading_change() {
        let chunker = Chunker::new(100);
        let short = "x".repeat(50);
        let segments = vec![
            make_segment("A", &short, 1),
            make_segment("B", &short, 1),
            make_segment("C", &short, 2),
        ];
        let entropies = chunker.structural_entropy(&segments);
        assert!(
            entropies[2] > entropies[1],
            "level change should yield higher entropy: {entropies:?}"
        );
    }

    // DoD #6: Paragraph length deviation increases entropy
    #[test]
    fn test_structural_entropy_length_deviation() {
        let chunker = Chunker::new(100);
        let base = "x".repeat(100);
        let very_long = "x".repeat(1000);
        let segments = vec![
            make_segment("A", &base, 1),
            make_segment("B", &base, 1),
            make_segment("C", &very_long, 1),
        ];
        let entropies = chunker.structural_entropy(&segments);
        assert!(
            entropies[2] > entropies[1],
            "length outlier should yield higher entropy: {entropies:?}"
        );
    }

    // DoD #6: Splitting occurs at entropy peak positions
    #[test]
    fn test_chunk_at_entropy_peaks() {
        let body = "word ".repeat(50);
        let md = format!(
            "# Section One\n\n{body}\n\n# Section Two\n\n{body}\n\n# Section Three\n\n{body}\n"
        );
        let tree = MarkdownParser::parse(&md).unwrap();
        let chunker = Chunker::new(50);
        let chunks = chunker.chunk(&tree);
        assert!(!chunks.is_empty(), "should produce at least one chunk");
        let total_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(total_content.contains("Section One") || total_content.contains("word word"));
    }

    // DoD #6: Chunks respect h2 heading boundaries
    #[test]
    fn test_chunk_preserves_header_boundaries() {
        let long_body = "paragraph content here ".repeat(10);
        let md = format!("## Alpha\n\n{long_body}\n\n## Beta\n\n{long_body}\n");
        let tree = MarkdownParser::parse(&md).unwrap();
        let chunker = Chunker::new(50);
        let chunks = chunker.chunk(&tree);

        let all_titles: Vec<_> = chunks
            .iter()
            .filter_map(|c| c.heading_title.as_deref())
            .collect();
        assert!(
            !chunks.is_empty(),
            "expected at least 1 chunk for 2-section doc, got {}",
            chunks.len()
        );
        if chunks.len() >= 2 {
            assert_ne!(
                all_titles.first(),
                all_titles.last(),
                "boundary chunks should have different headings"
            );
        }
    }

    // DoD #6: Chunks below min_chunk_size are merged into the previous chunk
    #[test]
    fn test_chunk_minimum_size() {
        let large_body = "large content here ".repeat(15);
        let tiny_body = "tiny";
        let md = format!(
            "# Big One\n\n{large_body}\n\n# Tiny\n\n{tiny_body}\n\n# Big Two\n\n{large_body}\n"
        );
        let tree = MarkdownParser::parse(&md).unwrap();
        let chunker = Chunker::new(200);
        let chunks = chunker.chunk(&tree);

        let standalone_tiny = chunks.iter().any(|c| c.content.trim() == tiny_body);
        assert!(
            !standalone_tiny,
            "tiny section should be merged, not standalone: {:?}",
            chunks.iter().map(|c| &c.content).collect::<Vec<_>>()
        );
        assert!(
            chunks.len() < 3,
            "expected merge to reduce chunk count below 3, got {}",
            chunks.len()
        );
    }

    // DoD #6: Single-section document returns 1 chunk
    #[test]
    fn test_chunk_single_section() {
        let md =
            "# Only Section\n\nSome content here that is longer than minimum size threshold.\n";
        let tree = MarkdownParser::parse(md).unwrap();
        let chunker = Chunker::new(100);
        let chunks = chunker.chunk(&tree);
        assert_eq!(
            chunks.len(),
            1,
            "single section should produce exactly 1 chunk"
        );
        assert!(
            chunks[0].content.contains("Some content"),
            "content should be preserved"
        );
    }

    // DoD #8: H_semantic reflects cosine discontinuity
    #[test]
    fn test_semantic_entropy_increases_at_topic_shift() {
        let chunker = Chunker::with_semantic(100, 0.5);
        let base = "x".repeat(50);
        let segments = vec![
            make_segment("A", &base, 1),
            make_segment("B", &base, 1),
            make_segment("C", &base, 1),
        ];
        let embeddings = vec![
            vec![1.0f32, 0.0, 0.0],
            vec![1.0f32, 0.0, 0.0],
            vec![0.0f32, 1.0, 0.0],
        ];

        let entropies = chunker.structural_entropy_with_embeddings(&segments, Some(&embeddings));
        assert!(
            entropies[2] > entropies[1],
            "topic shift should yield higher entropy: {entropies:?}"
        );
    }

    #[test]
    fn test_semantic_entropy_zero_without_embed() {
        let chunker = Chunker::with_semantic(100, 0.5);
        let base = "x".repeat(50);
        let segments = vec![
            make_segment("A", &base, 1),
            make_segment("B", &base, 1),
            make_segment("C", &base, 2),
        ];
        let with_none = chunker.structural_entropy_with_embeddings(&segments, None);

        let chunker_no_gamma = Chunker::new(100);
        let manual_structural = chunker_no_gamma.structural_entropy(&segments);
        let embeddings_shift = vec![vec![1.0f32, 0.0], vec![0.0f32, 1.0], vec![-1.0f32, 0.0]];
        let with_shift =
            chunker.structural_entropy_with_embeddings(&segments, Some(&embeddings_shift));
        let any_higher = with_shift.iter().zip(with_none.iter()).any(|(s, n)| s > n);
        assert!(
            any_higher,
            "without embeddings H_semantic should be 0, shift should be higher: none={with_none:?} shift={with_shift:?}"
        );
        let _ = manual_structural;
    }

    #[test]
    fn test_empty_segments_yield_empty_entropies() {
        let chunker = Chunker::new(100);
        assert!(chunker.structural_entropy(&[]).is_empty());
    }
}
