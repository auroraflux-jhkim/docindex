//! Input validation and hardening types for queries and filesystem paths.

use std::fmt;
use std::ops::Deref;
use std::path::{Component, Path, PathBuf};

/// Maximum permitted length of a search query in Unicode scalar values.
pub const MAX_QUERY_LEN: usize = 500;

/// Error returned when user-supplied input fails validation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ValidationError {
    /// The query exceeded [`MAX_QUERY_LEN`] characters.
    #[error("query exceeds maximum length of {MAX_QUERY_LEN} characters (got {0})")]
    QueryTooLong(usize),
    /// The query contained an ASCII control character (`0x00..=0x1F` or `0x7F`).
    #[error("query contains control characters")]
    ControlCharacter,
    /// The path contained a parent-directory (`..`) traversal component.
    #[error("path traversal detected: {0}")]
    PathTraversal(String),
}

/// A search query that has been validated against length and control-character rules.
///
/// # Examples
///
/// ```
/// use docindex::hardening::ValidatedQuery;
///
/// let query = ValidatedQuery::new("attention mechanism").unwrap();
/// assert_eq!(query.as_str(), "attention mechanism");
/// assert!(ValidatedQuery::new("bad\x00query").is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ValidatedQuery(String);

impl ValidatedQuery {
    /// Validates `query` and wraps it in a [`ValidatedQuery`].
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::QueryTooLong`] if `query` has more than [`MAX_QUERY_LEN`]
    /// characters, or [`ValidationError::ControlCharacter`] if it contains ASCII control bytes.
    pub fn new(query: impl Into<String>) -> Result<Self, ValidationError> {
        let query = query.into();
        validate_query(&query)?;
        Ok(Self(query))
    }

    /// Returns the validated query as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes the wrapper and returns the inner `String`.
    pub fn into_inner(self) -> String {
        self.0
    }
}

impl Deref for ValidatedQuery {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for ValidatedQuery {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ValidatedQuery {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A filesystem path that has been validated to contain no `..` traversal components.
///
/// # Examples
///
/// ```
/// use docindex::hardening::SafePath;
///
/// let safe = SafePath::new("./docs/readme.md").unwrap();
/// assert_eq!(safe.as_path().file_name().and_then(|n| n.to_str()), Some("readme.md"));
/// assert!(SafePath::new("../secret.md").is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SafePath(PathBuf);

impl SafePath {
    /// Validates `path` and wraps it in a [`SafePath`].
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::PathTraversal`] if `path` contains a `..` component.
    pub fn new(path: impl Into<PathBuf>) -> Result<Self, ValidationError> {
        let path = path.into();
        validate_path(&path)?;
        Ok(Self(path))
    }

    /// Returns the validated path as a [`Path`] slice.
    pub fn as_path(&self) -> &Path {
        &self.0
    }

    /// Consumes the wrapper and returns the inner [`PathBuf`].
    pub fn into_inner(self) -> PathBuf {
        self.0
    }
}

impl Deref for SafePath {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<Path> for SafePath {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

/// Validates that `query` is within [`MAX_QUERY_LEN`] characters and free of ASCII control bytes.
///
/// # Errors
///
/// Returns [`ValidationError::QueryTooLong`] or [`ValidationError::ControlCharacter`].
pub fn validate_query(query: &str) -> Result<(), ValidationError> {
    let char_count = query.chars().count();
    if char_count > MAX_QUERY_LEN {
        return Err(ValidationError::QueryTooLong(char_count));
    }
    if query.chars().any(|c| (c as u32) < 0x20 || c as u32 == 0x7F) {
        return Err(ValidationError::ControlCharacter);
    }
    Ok(())
}

/// Validates that `path` does not contain any parent-directory (`..`) components.
///
/// # Errors
///
/// Returns [`ValidationError::PathTraversal`] if a `..` component is encountered.
pub fn validate_path(path: &Path) -> Result<(), ValidationError> {
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(ValidationError::PathTraversal(
            path.to_string_lossy().into_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn valid_query_plain() {
        assert!(validate_query("hello world").is_ok());
        assert_eq!(
            ValidatedQuery::new("hello world").unwrap().as_str(),
            "hello world"
        );
    }

    #[test]
    fn valid_query_unicode() {
        assert!(validate_query("café naïve résumé").is_ok());
    }

    #[test]
    fn valid_query_max_length() {
        let q = "a".repeat(500);
        assert!(validate_query(&q).is_ok());
    }

    #[test]
    fn invalid_query_too_long() {
        let q = "a".repeat(501);
        assert!(matches!(
            validate_query(&q),
            Err(ValidationError::QueryTooLong(501))
        ));
    }

    #[test]
    fn invalid_query_control_char_null() {
        assert!(matches!(
            validate_query("hello\x00world"),
            Err(ValidationError::ControlCharacter)
        ));
    }

    #[test]
    fn invalid_query_control_char_tab() {
        assert!(matches!(
            validate_query("hello\tworld"),
            Err(ValidationError::ControlCharacter)
        ));
    }

    #[test]
    fn invalid_query_del_char() {
        assert!(matches!(
            validate_query("hello\x7fworld"),
            Err(ValidationError::ControlCharacter)
        ));
    }

    #[test]
    fn path_traversal_parent_dir() {
        let p = PathBuf::from("../etc/passwd");
        assert!(matches!(
            validate_path(&p),
            Err(ValidationError::PathTraversal(_))
        ));
        assert!(SafePath::new(&p).is_err());
    }

    #[test]
    fn path_traversal_deep() {
        let p = PathBuf::from("../../secrets");
        assert!(matches!(
            validate_path(&p),
            Err(ValidationError::PathTraversal(_))
        ));
    }

    #[test]
    fn path_ok_relative_current() {
        let p = PathBuf::from("./docs/readme.md");
        assert!(validate_path(&p).is_ok());
        assert_eq!(SafePath::new(&p).unwrap().as_path(), p.as_path());
    }

    #[test]
    fn path_ok_absolute() {
        let p = PathBuf::from("/home/user/docs/readme.md");
        assert!(validate_path(&p).is_ok());
    }
}
