use schemars::JsonSchema;

use crate::mcp::SearchParams;

pub fn schema_for_search() -> serde_json::Value {
    let schema = schemars::schema_for!(SearchParams);
    serde_json::to_value(schema).unwrap_or_else(|_| serde_json::json!({}))
}

#[derive(Debug, serde::Deserialize, JsonSchema)]
pub struct InfoParams {}

pub fn schema_for_info() -> serde_json::Value {
    let schema = schemars::schema_for!(InfoParams);
    serde_json::to_value(schema).unwrap_or_else(|_| serde_json::json!({}))
}

pub fn list_schemas() -> Vec<&'static str> {
    vec!["search", "info"]
}

pub fn get_schema(command: &str) -> Option<serde_json::Value> {
    match command {
        "search" => Some(schema_for_search()),
        "info" => Some(schema_for_info()),
        _ => None,
    }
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
