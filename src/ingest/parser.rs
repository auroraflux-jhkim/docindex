//! Document parsers converting Markdown and PDF inputs into hierarchical [`DocumentTree`]s.

use std::path::Path;

use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};

use crate::error::{Error, Result};
use crate::store::NodeRecord;
use crate::types::{DocId, NodeId, NodeType};

pub use crate::types::SourceType;

/// A structural node extracted from a Markdown or PDF document.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct DocumentNode {
    /// Optional heading title (always `None` for root and PDF paragraph nodes).
    pub title: Option<String>,
    /// Extracted body text belonging directly to this node.
    pub content: String,
    /// Hierarchy level (`0` = root, `1..=6` = Markdown headings, `1` = PDF paragraphs).
    pub level: u32,
    /// Indices into [`DocumentTree::nodes`] for direct child nodes.
    pub children: Vec<usize>,
    /// Starting byte offset in the source text.
    pub start_offset: usize,
    /// Ending byte offset in the source text.
    pub end_offset: usize,
}

/// Hierarchical representation of a parsed document.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct DocumentTree {
    /// Flat arena of document nodes, with the root node at index `0`.
    pub nodes: Vec<DocumentNode>,
    /// Format of the source document.
    pub source_type: SourceType,
}

impl DocumentTree {
    /// Returns the root node of the tree, if present.
    pub fn root(&self) -> Option<&DocumentNode> {
        self.nodes.first()
    }

    /// Converts this tree into [`NodeRecord`] values ready for [`crate::Store::save_nodes`].
    ///
    /// Computes parent references in `O(N)` time using local slice indices as temporary node IDs.
    #[allow(clippy::cast_possible_wrap)]
    pub fn to_node_records(&self, doc_id: DocId, vector_dim: usize) -> Vec<NodeRecord> {
        let mut parent_of: Vec<Option<usize>> = vec![None; self.nodes.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            for &child_idx in &node.children {
                if let Some(slot) = parent_of.get_mut(child_idx) {
                    *slot = Some(i);
                }
            }
        }

        let dim = i64::try_from(vector_dim).unwrap_or(i64::MAX);

        self.nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let mut rec = NodeRecord::new(
                    NodeId::new(i as i64),
                    doc_id,
                    parent_of[i].map(|p| NodeId::new(p as i64)),
                    i64::from(n.level),
                    if n.level == 0 {
                        NodeType::Root
                    } else {
                        NodeType::Section
                    },
                    n.title.clone(),
                    n.content.clone(),
                );
                rec.start_offset = n.start_offset as i64;
                rec.end_offset = n.end_offset as i64;
                rec.vector_dim = dim;
                rec
            })
            .collect()
    }
}

/// Parses Markdown text into a heading-based [`DocumentTree`].
///
/// # Examples
///
/// ```
/// use docindex::{MarkdownParser, SourceType};
///
/// let tree = MarkdownParser::parse("# Intro\n\nHello.\n\n## Details\n\nMore text.\n").unwrap();
/// assert_eq!(tree.source_type, SourceType::Markdown);
/// assert_eq!(tree.nodes.len(), 3);
/// ```
pub struct MarkdownParser;

impl MarkdownParser {
    /// Parses Markdown `content` into a [`DocumentTree`].
    ///
    /// # Errors
    ///
    /// Currently infallible for valid UTF-8 input; returns [`Result`] for symmetry with
    /// [`PdfParser::parse`].
    pub fn parse(content: &str) -> Result<DocumentTree> {
        let mut nodes: Vec<DocumentNode> = vec![DocumentNode {
            title: None,
            content: String::new(),
            level: 0,
            children: Vec::new(),
            start_offset: 0,
            end_offset: content.len(),
        }];

        let parser = Parser::new_ext(content, Options::all());

        // Stack of (node_index, level) tracking active heading ancestors; root (0, 0) stays at base.
        let mut ancestor_stack: Vec<(usize, u32)> = vec![(0, 0)];
        let mut current_text = String::new();
        let mut in_heading = false;
        let mut heading_level: u32 = 0;
        let mut byte_offset: usize = 0;

        for event in parser {
            match event {
                Event::Start(Tag::Heading { level, .. }) => {
                    let trimmed = current_text.trim();
                    if !trimmed.is_empty()
                        && let Some(&(top, _)) = ancestor_stack.last()
                    {
                        nodes[top].content.push_str(trimmed);
                    }
                    current_text.clear();
                    in_heading = true;
                    heading_level = heading_level_to_u32(level);
                }
                Event::End(TagEnd::Heading(_)) => {
                    in_heading = false;
                    let title = current_text.trim().to_string();
                    current_text.clear();

                    let new_idx = nodes.len();
                    nodes.push(DocumentNode {
                        title: (!title.is_empty()).then_some(title),
                        content: String::new(),
                        level: heading_level,
                        children: Vec::new(),
                        start_offset: byte_offset,
                        end_offset: content.len(),
                    });

                    while let Some(&(_, lvl)) = ancestor_stack.last() {
                        if lvl >= heading_level {
                            ancestor_stack.pop();
                        } else {
                            break;
                        }
                    }

                    let parent_idx = ancestor_stack.last().map_or(0, |&(idx, _)| idx);
                    nodes[parent_idx].children.push(new_idx);
                    ancestor_stack.push((new_idx, heading_level));
                }
                Event::Text(t) => {
                    current_text.push_str(&t);
                    byte_offset += t.len();
                }
                Event::SoftBreak | Event::HardBreak if !in_heading => {
                    current_text.push('\n');
                }
                _ => {}
            }
        }

        let trimmed = current_text.trim();
        if !trimmed.is_empty()
            && let Some(&(top, _)) = ancestor_stack.last()
        {
            nodes[top].content.push_str(trimmed);
        }

        // If the document has no headings, wrap root body text into a single level-1 child node.
        if nodes.len() == 1 && !nodes[0].content.is_empty() {
            let body = std::mem::take(&mut nodes[0].content);
            nodes.push(DocumentNode {
                title: None,
                content: body,
                level: 1,
                children: Vec::new(),
                start_offset: 0,
                end_offset: content.len(),
            });
            nodes[0].children.push(1);
        }

        Ok(DocumentTree {
            nodes,
            source_type: SourceType::Markdown,
        })
    }
}

const fn heading_level_to_u32(level: HeadingLevel) -> u32 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

/// Extracts plain text from PDF files into a paragraph-based [`DocumentTree`].
pub struct PdfParser;

impl PdfParser {
    /// Extracts text from the PDF at `path` and splits blank-line-separated paragraphs into
    /// child nodes under the root node.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Parse`] if PDF text extraction fails.
    pub fn parse(path: &Path) -> Result<DocumentTree> {
        let text = pdf_extract::extract_text(path).map_err(|e| Error::Parse(e.to_string()))?;

        let mut nodes: Vec<DocumentNode> = vec![DocumentNode {
            title: None,
            content: String::new(),
            level: 0,
            children: Vec::new(),
            start_offset: 0,
            end_offset: text.len(),
        }];

        for para in text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
            let child_idx = nodes.len();
            nodes.push(DocumentNode {
                title: None,
                content: para.to_string(),
                level: 1,
                children: Vec::new(),
                start_offset: 0,
                end_offset: 0,
            });
            nodes[0].children.push(child_idx);
        }

        Ok(DocumentTree {
            nodes,
            source_type: SourceType::Pdf,
        })
    }
}
