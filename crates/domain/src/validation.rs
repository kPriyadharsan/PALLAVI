use serde_json::{Map, Value};

use crate::error::DomainError;

/// Maximum permitted character length for a single memory content payload.
pub const MAX_MEMORY_CONTENT_CHARS: usize = 100_000;

/// Maximum permitted length for logical source labels and identifiers.
pub const MAX_LABEL_CHARS: usize = 128;

/// Maximum permitted length for optional source URIs or titles.
pub const MAX_URI_OR_TITLE_CHARS: usize = 2_048;

/// Validates and normalizes a required non-empty text field bounded by `max_chars`.
pub fn validate_non_empty_text(
    field: &str,
    value: &str,
    max_chars: usize,
) -> Result<String, DomainError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(DomainError::Validation(format!("{field} cannot be empty")));
    }

    let char_count = trimmed.chars().count();
    if char_count > max_chars {
        return Err(DomainError::Validation(format!(
            "{field} exceeds maximum length of {max_chars} characters (got {char_count})"
        )));
    }

    Ok(trimmed.to_owned())
}

/// Validates an optional text field: trims whitespace and rejects empty or oversized values.
pub fn validate_optional_text(
    field: &str,
    value: Option<&str>,
    max_chars: usize,
) -> Result<Option<String>, DomainError> {
    match value {
        None => Ok(None),
        Some(raw) => validate_non_empty_text(field, raw, max_chars).map(Some),
    }
}

/// Validates that a finite scalar falls within the closed unit interval `[0.0, 1.0]`.
pub fn validate_unit_interval(field: &str, value: f32) -> Result<f32, DomainError> {
    if !value.is_finite() {
        return Err(DomainError::Validation(format!(
            "{field} must be a finite number"
        )));
    }
    if !(0.0..=1.0).contains(&value) {
        return Err(DomainError::Validation(format!(
            "{field} must be between 0.0 and 1.0 inclusive (got {value})"
        )));
    }
    Ok(value)
}

/// Validates that metadata is a JSON object (normalizing `Value::Null` to `{}`).
pub fn validate_metadata_object(value: Value) -> Result<Value, DomainError> {
    match value {
        Value::Null => Ok(Value::Object(Map::new())),
        obj @ Value::Object(_) => Ok(obj),
        _ => Err(DomainError::Validation(
            "metadata must be a JSON object".to_owned(),
        )),
    }
}

/// Validates a vector collection identifier for alphanumeric, underscore, and hyphen safety.
pub fn validate_collection_name(name: &str) -> Result<String, DomainError> {
    let trimmed = validate_non_empty_text("collection_name", name, MAX_LABEL_CHARS)?;
    let valid = trimmed
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-');

    if !valid {
        return Err(DomainError::Validation(
            "collection_name may only contain ASCII letters, digits, '_' and '-'".to_owned(),
        ));
    }

    Ok(trimmed)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn rejects_empty_text() {
        let err = validate_non_empty_text("content", "   \n\t ", 100).unwrap_err();
        assert!(matches!(err, DomainError::Validation(_)));
    }

    #[test]
    fn rejects_out_of_range_unit_interval() {
        assert!(validate_unit_interval("importance", -0.01).is_err());
        assert!(validate_unit_interval("importance", 1.01).is_err());
        assert!(validate_unit_interval("importance", f32::NAN).is_err());
        assert!((validate_unit_interval("importance", 0.75).unwrap() - 0.75).abs() < f32::EPSILON);
    }

    #[test]
    fn normalizes_null_metadata_to_empty_object() {
        let normalized = validate_metadata_object(Value::Null).unwrap();
        assert_eq!(normalized, json!({}));
    }

    #[test]
    fn rejects_non_object_metadata() {
        assert!(validate_metadata_object(json!(["bad"])).is_err());
        assert!(validate_metadata_object(json!("scalar")).is_err());
    }

    #[test]
    fn validates_collection_names() {
        assert_eq!(
            validate_collection_name("pallavi_memories-v1").unwrap(),
            "pallavi_memories-v1"
        );
        assert!(validate_collection_name("bad name/1").is_err());
    }
}
