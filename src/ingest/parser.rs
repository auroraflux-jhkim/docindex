use anyhow::Result;
use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};

#[derive(Debug, Clone, PartialEq)]
pub enum SourceType {
    Markdown,
    Pdf,
}

#[derive(Debug, Clone)]
pub struct DocumentNode {
    pub title: Option<String>,
    pub content: String,
    pub level: u32,
    pub children: Vec<usize>,
    pub start_offset: usize,
    pub end_offset: usize,
}

pub struct DocumentTree {
    pub nodes: Vec<DocumentNode>,
    pub source_type: SourceType,
}

impl DocumentTree {
    pub fn root(&self) -> &DocumentNode {
        &self.nodes[0]
    }
}

pub struct MarkdownParser;

impl MarkdownParser {
    pub fn parse(content: &str) -> Result<DocumentTree> {
        let mut nodes: Vec<DocumentNode> = Vec::new();

        // Root node always exists at index 0
        nodes.push(DocumentNode {
            title: None,
            content: String::new(),
            level: 0,
            children: Vec::new(),
            start_offset: 0,
            end_offset: content.len(),
        });

        let opts = Options::all();
        let parser = Parser::new_ext(content, opts);

        // Stack of (node_index, level) for ancestor tracking
        let mut ancestor_stack: Vec<(usize, u32)> = vec![(0, 0)];
        let mut current_text = String::new();
        let mut in_heading = false;
        let mut heading_level: u32 = 0;
        let mut byte_offset: usize = 0;

        for event in parser {
            match event {
                Event::Start(Tag::Heading { level, .. }) => {
                    // Flush pending text to current ancestor
                    if !current_text.trim().is_empty() {
                        let top = ancestor_stack.last().copied().unwrap().0;
                        nodes[top].content.push_str(current_text.trim());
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
                        title: if title.is_empty() { None } else { Some(title) },
                        content: String::new(),
                        level: heading_level,
                        children: Vec::new(),
                        start_offset: byte_offset,
                        end_offset: content.len(),
                    });

                    // Pop ancestors that are same or deeper level
                    while let Some(&(_, lvl)) = ancestor_stack.last() {
                        if lvl >= heading_level {
                            ancestor_stack.pop();
                        } else {
                            break;
                        }
                    }

                    // Attach to current parent
                    let parent_idx = ancestor_stack.last().copied().unwrap().0;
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

        // Flush remaining text
        if !current_text.trim().is_empty() {
            let top = ancestor_stack.last().copied().unwrap().0;
            nodes[top].content.push_str(current_text.trim());
        }

        // If only root node and it has no children, add a single chunk node for content
        if nodes.len() == 1 && !nodes[0].content.is_empty() {
            let content_clone = nodes[0].content.clone();
            let child_idx = 1;
            nodes.push(DocumentNode {
                title: None,
                content: content_clone.clone(),
                level: 1,
                children: Vec::new(),
                start_offset: 0,
                end_offset: content.len(),
            });
            nodes[0].content = String::new();
            nodes[0].children.push(child_idx);
        }

        Ok(DocumentTree {
            nodes,
            source_type: SourceType::Markdown,
        })
    }
}

fn heading_level_to_u32(level: HeadingLevel) -> u32 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

pub struct PdfParser;

impl PdfParser {
    pub fn parse(path: &std::path::Path) -> Result<DocumentTree> {
        let text = pdf_extract::extract_text(path).map_err(|e| anyhow::anyhow!("{e}"))?;

        let mut nodes: Vec<DocumentNode> = Vec::new();

        nodes.push(DocumentNode {
            title: None,
            content: String::new(),
            level: 0,
            children: Vec::new(),
            start_offset: 0,
            end_offset: text.len(),
        });

        let paragraphs: Vec<&str> = text
            .split("\n\n")
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .collect();

        for para in paragraphs {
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
