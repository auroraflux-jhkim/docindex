//! JSON Schema generation for `docindex` tool and subcommand parameters.

use std::str::FromStr;

use schemars::JsonSchema;

use crate::error::{Error, Result};
use crate::mcp::SearchParams;

/// Supported subcommands with exported JSON Schemas.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SchemaCommand {
    /// Parameters for the `search` command / MCP tool.
    Search,
    /// Parameters for the `info` command / MCP tool.
    Info,
}

impl SchemaCommand {
    /// Returns the canonical command name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Search => "search",
            Self::Info => "info",
        }
    }

    /// Returns the JSON Schema document for this command.
    pub fn schema(self) -> serde_json::Value {
        match self {
            Self::Search => schema_for_search(),
            Self::Info => schema_for_info(),
        }
    }
}

impl FromStr for SchemaCommand {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "search" => Ok(Self::Search),
            "info" => Ok(Self::Info),
            _ => Err(Error::NotFound(format!("unknown command: {s}"))),
        }
    }
}

/// Empty parameter schema for the `info` command/tool.
#[derive(Debug, serde::Deserialize, JsonSchema)]
pub struct InfoParams {}

/// Generates the JSON Schema for [`SearchParams`].
pub fn schema_for_search() -> serde_json::Value {
    let schema = schemars::schema_for!(SearchParams);
    serde_json::to_value(schema).unwrap_or_else(|_| serde_json::json!({}))
}

/// Generates the JSON Schema for [`InfoParams`].
pub fn schema_for_info() -> serde_json::Value {
    let schema = schemars::schema_for!(InfoParams);
    serde_json::to_value(schema).unwrap_or_else(|_| serde_json::json!({}))
}

/// Lists all available schema command names.
pub fn list_schemas() -> Vec<&'static str> {
    vec![SchemaCommand::Search.as_str(), SchemaCommand::Info.as_str()]
}

/// Returns the JSON Schema for `command`, or `None` if `command` is unknown.
pub fn get_schema(command: &str) -> Option<serde_json::Value> {
    command
        .parse::<SchemaCommand>()
        .ok()
        .map(SchemaCommand::schema)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_schemas_not_empty() {
        assert!(!list_schemas().is_empty());
    }

    #[test]
    fn schema_search_has_properties() {
        let schema = schema_for_search();
        assert!(
            schema.get("properties").is_some(),
            "schema must have 'properties' key"
        );
    }

    #[test]
    fn get_schema_search_valid_json_schema() {
        let schema = get_schema("search").expect("search schema must exist");
        assert!(schema.get("properties").is_some());
    }

    #[test]
    fn get_schema_unknown_returns_none() {
        assert!(get_schema("nonexistent").is_none());
    }
}
