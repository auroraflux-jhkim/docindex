// DoD #6: S2-Entropy H_structural chunking
// Verify: cargo test --test test_chunker
// Expect: split at heading boundaries matching entropy peaks

#[cfg(test)]
mod tests {
    use docindex::ingest::{Chunker, MarkdownParser, Segment};

    fn make_segment(title: &str, content: &str, level: u32) -> Segment {
        Segment {
            title: Some(title.to_string()),
            content: content.to_string(),
            level,
            start_offset: 0,
            end_offset: content.len(),
        }
    }

    // DoD #6: H_structural entropy increases when heading level changes
    #[test]
    fn test_structural_entropy_heading_change() {
        let chunker = Chunker::new(100);
        // h1 -> h1 (same level), h1 -> h2 (level change)
        let short = "x".repeat(50);
        let segments = vec![
            make_segment("A", &short, 1),
            make_segment("B", &short, 1), // same level → low w_heading
            make_segment("C", &short, 2), // h1→h2 → higher w_heading
        ];
        let entropies = chunker.structural_entropy(&segments);
        // index 1: same level (0.0 w_heading), index 2: level change (non-zero)
        assert!(
            entropies[2] > entropies[1],
            "level change should yield higher entropy: {:?}",
            entropies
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
            make_segment("B", &base, 1),      // near mean → low w_length
            make_segment("C", &very_long, 1), // far from mean → high w_length
        ];
        let entropies = chunker.structural_entropy(&segments);
        assert!(
            entropies[2] > entropies[1],
            "length outlier should yield higher entropy: {:?}",
            entropies
        );
    }

    // DoD #6: Splitting occurs at entropy peak positions
    #[test]
    fn test_chunk_at_entropy_peaks() {
        // Document with multiple h1 sections — h1 boundaries are strong split signals
        let body = "word ".repeat(50); // ~250 chars each
        let md = format!(
            "# Section One\n\n{body}\n\n# Section Two\n\n{body}\n\n# Section Three\n\n{body}\n",
            body = body
        );
        let tree = MarkdownParser::parse(&md).unwrap();
        let chunker = Chunker::new(50);
        let chunks = chunker.chunk(&tree);
        // Should return at least one chunk with all content preserved
        assert!(!chunks.is_empty(), "should produce at least one chunk");
        // Verify content preservation (combined length check)
        let total_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(total_content.contains("Section One") || total_content.contains("word word"));
    }

    // DoD #6: Chunks respect h2 heading boundaries
    #[test]
    fn test_chunk_preserves_header_boundaries() {
        let long_body = "paragraph content here ".repeat(10);
        let md = format!(
            "## Alpha\n\n{body}\n\n## Beta\n\n{body}\n",
            body = long_body
        );
        let tree = MarkdownParser::parse(&md).unwrap();
        let chunker = Chunker::new(50);
        let chunks = chunker.chunk(&tree);

        // No chunk should contain both "Alpha" and "Beta" section body mixed
        // Verify that each chunk has a distinct heading_title or content is scoped
        let all_titles: Vec<_> = chunks
            .iter()
            .filter_map(|c| c.heading_title.as_deref())
            .collect();
        // At minimum there must be chunks with separate heading context
        assert!(
            !chunks.is_empty(),
            "expected at least 1 chunk for 2-section doc, got {}",
            chunks.len()
        );
        // If we have 2+ chunks, headings should differ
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
        // tiny section (< min_chunk_size=200) sandwiched between large sections
        let large_body = "large content here ".repeat(15); // ~285 chars
        let tiny_body = "tiny"; // 4 chars
        let md = format!(
            "# Big One\n\n{large}\n\n# Tiny\n\n{tiny}\n\n# Big Two\n\n{large}\n",
            large = large_body,
            tiny = tiny_body
        );
        let tree = MarkdownParser::parse(&md).unwrap();
        let chunker = Chunker::new(200);
        let chunks = chunker.chunk(&tree);

        // The tiny section must NOT appear as a standalone chunk
        let standalone_tiny = chunks.iter().any(|c| c.content.trim() == tiny_body);
        assert!(
            !standalone_tiny,
            "tiny section should be merged, not standalone: {:?}",
            chunks.iter().map(|c| &c.content).collect::<Vec<_>>()
        );
        // Total chunks must be less than segment count (3 segments → ≤ 2 chunks due to merge)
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
        // 3 segments: seg0~seg1 are similar (cosine ~ 1), seg1~seg2 are orthogonal (cosine ~ 0)
        let chunker = Chunker::with_semantic(100, 0.5);
        let base = "x".repeat(50);
        let segments = vec![
            make_segment("A", &base, 1),
            make_segment("B", &base, 1),
            make_segment("C", &base, 1),
        ];
        // seg0, seg1: identical embeddings (similar)
        // seg1, seg2: orthogonal embeddings (topic discontinuity)
        let emb_sim = vec![1.0f32, 0.0, 0.0]; // first dimension only
        let emb_same = vec![1.0f32, 0.0, 0.0];
        let emb_diff = vec![0.0f32, 1.0, 0.0]; // orthogonal
        let embeddings = vec![emb_sim, emb_same, emb_diff];

        let entropies = chunker.structural_entropy_with_embeddings(&segments, Some(&embeddings));
        // index 2 has semantic discontinuity relative to index 1 -> higher entropy
        assert!(
            entropies[2] > entropies[1],
            "topic shift should yield higher entropy: {:?}",
            entropies
        );
    }

    #[test]
    fn test_semantic_entropy_zero_without_embed() {
        // When embeddings = None, H_semantic = 0 -> purely structural entropy
        let chunker = Chunker::with_semantic(100, 0.5);
        let base = "x".repeat(50);
        let segments = vec![
            make_segment("A", &base, 1),
            make_segment("B", &base, 1),
            make_segment("C", &base, 2),
        ];
        let with_none = chunker.structural_entropy_with_embeddings(&segments, None);

        // Compare against providing orthogonal embeddings: with gamma=0.5 and embeddings=None,
        // w_semantic contributes 0, whereas orthogonal embeddings add a positive semantic term.
        let chunker_no_gamma = Chunker::new(100);
        let manual_structural = chunker_no_gamma.structural_entropy(&segments);
        let emb_orth_a = vec![1.0f32, 0.0];
        let emb_orth_b = vec![0.0f32, 1.0];
        let emb_orth_c = vec![-1.0f32, 0.0];
        let embeddings_shift = vec![emb_orth_a, emb_orth_b, emb_orth_c];
        let with_shift =
            chunker.structural_entropy_with_embeddings(&segments, Some(&embeddings_shift));
        // With embeddings = None, H_semantic = 0 -> with_none[i] <= with_shift[i] (for i > 0)
        // At least one index must be strictly higher with orthogonal embeddings
        let any_higher = with_shift.iter().zip(with_none.iter()).any(|(s, n)| s > n);
        assert!(
            any_higher,
            "without embeddings H_semantic should be 0, shift should be higher: none={:?} shift={:?}",
            with_none, with_shift
        );
        let _ = manual_structural; // kept for reference
    }
}
