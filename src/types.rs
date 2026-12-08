//! Strongly typed domain identifiers and enums shared across `docindex`.

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::Error;

/// Default embedding vector dimension (`nomic-embed-text-v1.5`).
pub const DEFAULT_VECTOR_DIM: usize = 768;

/// Strongly typed SQLite document identifier.
///
/// Serializes transparently as a JSON integer so wire formats remain unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DocId(i64);

impl DocId {
    /// Creates a new [`DocId`] from a raw SQLite row ID.
    pub const fn new(id: i64) -> Self {
        Self(id)
    }

    /// Returns the underlying `i64` row ID.
    pub const fn get(self) -> i64 {
        self.0
    }
}

impl From<i64> for DocId {
    fn from(id: i64) -> Self {
        Self(id)
    }
}

impl From<DocId> for i64 {
    fn from(id: DocId) -> Self {
        id.0
    }
}

impl PartialEq<i64> for DocId {
    fn eq(&self, other: &i64) -> bool {
        self.0 == *other
    }
}

impl fmt::Display for DocId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for DocId {
    type Err = std::num::ParseIntError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        s.parse::<i64>().map(Self)
    }
}

/// Strongly typed SQLite node identifier.
///
/// Serializes transparently as a JSON integer so wire formats remain unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(i64);

impl NodeId {
    /// Creates a new [`NodeId`] from a raw SQLite row ID.
    pub const fn new(id: i64) -> Self {
        Self(id)
    }

    /// Returns the underlying `i64` row ID.
    pub const fn get(self) -> i64 {
        self.0
    }
}

impl From<i64> for NodeId {
    fn from(id: i64) -> Self {
        Self(id)
    }
}

impl From<NodeId> for i64 {
    fn from(id: NodeId) -> Self {
        id.0
    }
}

impl PartialEq<i64> for NodeId {
    fn eq(&self, other: &i64) -> bool {
        self.0 == *other
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for NodeId {
    type Err = std::num::ParseIntError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        s.parse::<i64>().map(Self)
    }
}

/// Supported input document formats.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SourceType {
    /// Markdown document (`.md`, `.markdown`).
    Markdown,
    /// Portable Document Format (`.pdf`).
    Pdf,
}

impl SourceType {
    /// Returns the canonical lowercase name stored in SQLite and emitted in JSON.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Pdf => "pdf",
        }
    }

    /// Infers a [`SourceType`] from a file extension (case-insensitive, without leading dot).
    pub fn from_extension(ext: &str) -> Option<Self> {
        if ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown") {
            Some(Self::Markdown)
        } else if ext.eq_ignore_ascii_case("pdf") {
            Some(Self::Pdf)
        } else {
            None
        }
    }

    /// Infers a [`SourceType`] from a filesystem path's extension.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    /// use docindex::SourceType;
    ///
    /// assert_eq!(SourceType::from_path(Path::new("notes.md")), Some(SourceType::Markdown));
    /// assert_eq!(SourceType::from_path(Path::new("paper.PDF")), Some(SourceType::Pdf));
    /// assert_eq!(SourceType::from_path(Path::new("notes.txt")), None);
    /// ```
    pub fn from_path(path: &Path) -> Option<Self> {
        path.extension()
            .and_then(|ext| ext.to_str())
            .and_then(Self::from_extension)
    }
}

impl fmt::Display for SourceType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SourceType {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("markdown") || s.eq_ignore_ascii_case("md") {
            Ok(Self::Markdown)
        } else if s.eq_ignore_ascii_case("pdf") {
            Ok(Self::Pdf)
        } else {
            Err(Error::UnsupportedFileType(s.to_string()))
        }
    }
}

/// Structural role of a node within a document or RAPTOR summary tree.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NodeType {
    /// Document root node (level 0).
    Root,
    /// Heading or paragraph section node.
    Section,
    /// Leaf chunk node.
    Leaf,
    /// RAPTOR cluster summary node.
    Summary,
}

impl NodeType {
    /// Returns the canonical lowercase string stored in SQLite and emitted in JSON.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Root => "root",
            Self::Section => "section",
            Self::Leaf => "leaf",
            Self::Summary => "summary",
        }
    }
}

impl fmt::Display for NodeType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NodeType {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "root" => Ok(Self::Root),
            "section" => Ok(Self::Section),
            "leaf" | "chunk" => Ok(Self::Leaf),
            "summary" => Ok(Self::Summary),
            other => Err(Error::Parse(format!("unknown node type: {other}"))),
        }
    }
}

/// Action taken by the filesystem watcher for a single target event.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WatchAction {
    /// The file was newly indexed or re-indexed after modification.
    Indexed,
    /// The file was removed from the index after deletion.
    Removed,
}

impl WatchAction {
    /// Returns the lowercase event label emitted in watcher JSON output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Indexed => "indexed",
            Self::Removed => "removed",
        }
    }
}

impl fmt::Display for WatchAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_serialize_as_plain_integers() {
        assert_eq!(serde_json::to_string(&DocId::new(7)).unwrap(), "7");
        assert_eq!(serde_json::to_string(&NodeId::new(42)).unwrap(), "42");
        assert_eq!(serde_json::from_str::<DocId>("7").unwrap(), DocId::new(7));
        assert_eq!(
            serde_json::from_str::<NodeId>("42").unwrap(),
            NodeId::new(42)
        );
    }

    #[test]
    fn source_type_from_path_handles_case() {
        assert_eq!(
            SourceType::from_path(Path::new("a.MD")),
            Some(SourceType::Markdown)
        );
        assert_eq!(
            SourceType::from_path(Path::new("b.markdown")),
            Some(SourceType::Markdown)
        );
        assert_eq!(
            SourceType::from_path(Path::new("c.Pdf")),
            Some(SourceType::Pdf)
        );
        assert_eq!(SourceType::from_path(Path::new("d.txt")), None);
        assert_eq!(SourceType::from_path(Path::new("noext")), None);
    }

    #[test]
    fn node_type_roundtrip() {
        for nt in [
            NodeType::Root,
            NodeType::Section,
            NodeType::Leaf,
            NodeType::Summary,
        ] {
            assert_eq!(nt.as_str().parse::<NodeType>().unwrap(), nt);
            let json = serde_json::to_string(&nt).unwrap();
            assert_eq!(serde_json::from_str::<NodeType>(&json).unwrap(), nt);
        }
        assert_eq!("chunk".parse::<NodeType>().unwrap(), NodeType::Leaf);
        assert!("bogus".parse::<NodeType>().is_err());
    }
}
