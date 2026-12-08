//! Typed error definitions and stable machine-readable error codes for `docindex`.

use std::fmt;
use std::io;

use serde::Serialize;

use crate::hardening::ValidationError;

/// Stable machine-readable error codes emitted in CLI JSON error output.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ErrorCode {
    /// Input failed validation (e.g. query too long, control characters, path traversal).
    ValidationFailed,
    /// Requested file, document, or schema command was not found.
    NotFound,
    /// SQLite database operation failed.
    DbError,
    /// Unexpected internal error.
    InternalError,
}

impl ErrorCode {
    /// Returns the wire-format string representation of this error code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ValidationFailed => "VALIDATION_FAILED",
            Self::NotFound => "NOT_FOUND",
            Self::DbError => "DB_ERROR",
            Self::InternalError => "INTERNAL_ERROR",
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Primary library error type for all fallible `docindex` operations.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Input failed hardening validation.
    #[error(transparent)]
    Validation(#[from] ValidationError),

    /// A requested document, file, model, or command was not found.
    #[error("{0}")]
    NotFound(String),

    /// A SQLite operation failed.
    #[error("database error: {0}")]
    Database(#[from] rusqlite::Error),

    /// An I/O error occurred while reading or writing files.
    #[error(transparent)]
    Io(#[from] io::Error),

    /// JSON serialization or deserialization failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Embedding model initialization or inference failed.
    #[error("embed error: {0}")]
    Embed(String),

    /// Summarization provider request or response parsing failed.
    #[error("summarize error: {0}")]
    Summarize(String),

    /// Document parsing failed.
    #[error("parse error: {0}")]
    Parse(String),

    /// The file extension is not supported for ingestion.
    #[error("Unsupported file type: {0}")]
    UnsupportedFileType(String),

    /// An unrecognized search strategy name was provided.
    #[error("unknown search strategy: {0}")]
    InvalidSearchStrategy(String),

    /// Attempted to repack a `vectors.bin` file that is already in v2 format.
    #[error("vectors.bin is already v2 format, nothing to do")]
    AlreadyRepacked,

    /// Vector storage data is malformed or an offset is out of bounds.
    #[error("{0}")]
    InvalidVectorData(String),

    /// Filesystem watcher setup or event error.
    #[error("watch error: {0}")]
    Watch(#[from] notify::Error),

    /// HTTP/MCP server startup or runtime error.
    #[error("{0}")]
    Server(String),

    /// Invalid CLI invocation or missing required mode flag.
    #[error("{0}")]
    Usage(String),
}

impl Error {
    /// Returns the stable [`ErrorCode`] corresponding to this error variant.
    pub fn code(&self) -> ErrorCode {
        match self {
            Self::Validation(_) | Self::InvalidSearchStrategy(_) => ErrorCode::ValidationFailed,
            Self::NotFound(_) => ErrorCode::NotFound,
            Self::Database(_) => ErrorCode::DbError,
            Self::Io(io_err) if io_err.kind() == io::ErrorKind::NotFound => ErrorCode::NotFound,
            Self::Io(_)
            | Self::Json(_)
            | Self::Embed(_)
            | Self::Summarize(_)
            | Self::Parse(_)
            | Self::UnsupportedFileType(_)
            | Self::AlreadyRepacked
            | Self::InvalidVectorData(_)
            | Self::Watch(_)
            | Self::Server(_)
            | Self::Usage(_) => ErrorCode::InternalError,
        }
    }
}

/// Convenience result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes_map_structurally() {
        assert_eq!(
            Error::from(ValidationError::ControlCharacter).code(),
            ErrorCode::ValidationFailed
        );
        assert_eq!(
            Error::InvalidSearchStrategy("bad".into()).code(),
            ErrorCode::ValidationFailed
        );
        assert_eq!(
            Error::NotFound("doc_id=42".into()).code(),
            ErrorCode::NotFound
        );
        assert_eq!(
            Error::from(io::Error::new(io::ErrorKind::NotFound, "missing")).code(),
            ErrorCode::NotFound
        );
        assert_eq!(
            Error::from(io::Error::new(io::ErrorKind::PermissionDenied, "denied")).code(),
            ErrorCode::InternalError
        );
        assert_eq!(
            Error::from(rusqlite::Error::QueryReturnedNoRows).code(),
            ErrorCode::DbError
        );
        assert_eq!(Error::AlreadyRepacked.code(), ErrorCode::InternalError);
        assert_eq!(ErrorCode::ValidationFailed.as_str(), "VALIDATION_FAILED");
        assert_eq!(ErrorCode::NotFound.as_str(), "NOT_FOUND");
        assert_eq!(ErrorCode::DbError.as_str(), "DB_ERROR");
        assert_eq!(ErrorCode::InternalError.as_str(), "INTERNAL_ERROR");
    }
}
