// DoD #3: Markdown file indexing
// Verify: cargo test --test test_parser
// Expect: creates heading-based tree nodes

#[cfg(test)]
mod tests {
    use docindex::ingest::{MarkdownParser, SourceType};

    // DoD #3: Markdown heading parsing -> tree node creation
    #[test]
    fn test_parse_markdown_headers() {
        let md =
            "# Title\n\nSome text.\n\n## Section A\n\nContent A.\n\n## Section B\n\nContent B.\n";
        let tree = MarkdownParser::parse(md).unwrap();

        // root(0) + Title(1) + Section A(2) + Section B(3)
        assert!(
            tree.nodes.len() >= 3,
            "expected at least 3 nodes, got {}",
            tree.nodes.len()
        );
        assert_eq!(tree.source_type, SourceType::Markdown);

        let titles: Vec<Option<String>> = tree.nodes.iter().map(|n| n.title.clone()).collect();
        assert!(
            titles.iter().any(|t| t.as_deref() == Some("Title")),
            "expected node with title 'Title'"
        );
        assert!(
            titles.iter().any(|t| t.as_deref() == Some("Section A")),
            "expected node with title 'Section A'"
        );
    }

    #[test]
    fn test_parse_nested_headers() {
        let md = "# H1\n\n## H2\n\n### H3\n\nDeep content.\n";
        let tree = MarkdownParser::parse(md).unwrap();

        // Find H1 node
        let h1 = tree
            .nodes
            .iter()
            .find(|n| n.title.as_deref() == Some("H1"))
            .unwrap();
        let h2_idx = h1
            .children
            .iter()
            .find(|&&idx| tree.nodes[idx].title.as_deref() == Some("H2"));
        assert!(h2_idx.is_some(), "H2 should be child of H1");

        let h2 = &tree.nodes[*h2_idx.unwrap()];
        let h3_idx = h2
            .children
            .iter()
            .find(|&&idx| tree.nodes[idx].title.as_deref() == Some("H3"));
        assert!(h3_idx.is_some(), "H3 should be child of H2");
    }

    #[test]
    fn test_parse_content_between_headers() {
        let md = "# Title\n\nThis is the abstract content.\n\n## Section\n\nSection body text.\n";
        let tree = MarkdownParser::parse(md).unwrap();

        let section = tree
            .nodes
            .iter()
            .find(|n| n.title.as_deref() == Some("Section"))
            .unwrap();
        assert!(
            section.content.contains("Section body text"),
            "section content should include body text, got: {:?}",
            section.content
        );
    }

    #[test]
    fn test_parse_empty_markdown() {
        let tree = MarkdownParser::parse("").unwrap();
        // Only root node
        assert_eq!(
            tree.nodes.len(),
            1,
            "empty MD should produce only root node"
        );
        assert_eq!(tree.nodes[0].level, 0);
    }

    #[test]
    fn test_parse_no_headers() {
        let md = "Just some plain text without any headers.\nAnother line.";
        let tree = MarkdownParser::parse(md).unwrap();
        // root + 1 chunk node
        assert_eq!(
            tree.nodes.len(),
            2,
            "no-header MD should produce root + 1 chunk"
        );
        assert!(
            !tree.nodes[1].content.is_empty(),
            "chunk node should have content"
        );
    }

    // DoD #5: PDF text extraction
    #[test]
    fn test_parse_pdf_text() {
        use docindex::ingest::PdfParser;
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let pdf_path = std::path::PathBuf::from(manifest).join("fixtures/sample.pdf");
        let tree = PdfParser::parse(&pdf_path).unwrap();

        assert!(
            tree.nodes.len() >= 2,
            "PDF should produce root + child nodes"
        );
        assert_eq!(tree.source_type, SourceType::Pdf);

        let all_content: String = tree
            .nodes
            .iter()
            .map(|n| n.content.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            all_content.to_lowercase().contains("raptor"),
            "should contain 'raptor'"
        );
    }

    #[test]
    fn test_parse_pdf_utf8() {
        use docindex::ingest::PdfParser;
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let pdf_path = std::path::PathBuf::from(manifest).join("fixtures/sample.pdf");
        let tree = PdfParser::parse(&pdf_path).unwrap();

        for node in &tree.nodes {
            assert!(std::str::from_utf8(node.content.as_bytes()).is_ok());
        }
    }
}
