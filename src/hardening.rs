use std::path::Path;

const MAX_QUERY_LEN: usize = 500;

#[derive(Debug)]
pub enum ValidationError {
    QueryTooLong(usize),
    ControlCharacter,
    PathTraversal(String),
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ValidationError::QueryTooLong(n) => {
                write!(
                    f,
                    "query exceeds maximum length of {MAX_QUERY_LEN} characters (got {n})"
                )
            }
            ValidationError::ControlCharacter => write!(f, "query contains control characters"),
            ValidationError::PathTraversal(p) => write!(f, "path traversal detected: {p}"),
        }
    }
}

impl std::error::Error for ValidationError {}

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

pub fn validate_path(path: &Path) -> Result<(), ValidationError> {
    let path_str = path.to_string_lossy().to_string();
    for component in path.components() {
        use std::path::Component;
        if matches!(component, Component::ParentDir) {
            return Err(ValidationError::PathTraversal(path_str));
        }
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
    }

    #[test]
    fn path_ok_absolute() {
        let p = PathBuf::from("/home/user/docs/readme.md");
        assert!(validate_path(&p).is_ok());
    }
}
