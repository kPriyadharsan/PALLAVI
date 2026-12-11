use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::error::DomainError;
use crate::validation::{
    MAX_LABEL_CHARS, MAX_URI_OR_TITLE_CHARS, validate_metadata_object, validate_optional_text,
};

/// Strongly typed identifier for an authoritative memory source record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MemorySourceId(Uuid);

impl MemorySourceId {
    /// Generates a new random v4 identifier.
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }

    /// Wraps an existing UUID.
    pub const fn from_uuid(id: Uuid) -> Self {
        Self(id)
    }

    /// Returns the underlying UUID.
    pub const fn as_uuid(&self) -> Uuid {
        self.0
    }
}

impl Default for MemorySourceId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for MemorySourceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Origin category for a memory source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    Conversation,
    Document,
    Observation,
    ToolOutput,
    Manual,
    System,
}

impl SourceKind {
    /// Canonical lowercase representation matching persistence constraints.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Conversation => "conversation",
            Self::Document => "document",
            Self::Observation => "observation",
            Self::ToolOutput => "tool_output",
            Self::Manual => "manual",
            Self::System => "system",
        }
    }
}

impl fmt::Display for SourceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SourceKind {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "conversation" => Ok(Self::Conversation),
            "document" => Ok(Self::Document),
            "observation" => Ok(Self::Observation),
            "tool_output" => Ok(Self::ToolOutput),
            "manual" => Ok(Self::Manual),
            "system" => Ok(Self::System),
            other => Err(DomainError::Validation(format!(
                "unsupported source_kind '{other}'"
            ))),
        }
    }
}

/// Input parameters for constructing a validated [`MemorySource`].
#[derive(Debug, Clone)]
pub struct NewMemorySource {
    pub kind: SourceKind,
    pub uri: Option<String>,
    pub title: Option<String>,
    pub external_ref: Option<String>,
    pub metadata: Value,
}

/// Authoritative provenance metadata describing where one or more memories originated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySource {
    pub id: MemorySourceId,
    pub kind: SourceKind,
    pub uri: Option<String>,
    pub title: Option<String>,
    pub external_ref: Option<String>,
    pub metadata: Value,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl MemorySource {
    /// Creates and validates a new [`MemorySource`] with current UTC timestamps.
    pub fn new(input: NewMemorySource) -> Result<Self, DomainError> {
        let now = Utc::now();
        Self::reconstitute(
            MemorySourceId::new(),
            input.kind,
            input.uri.as_deref(),
            input.title.as_deref(),
            input.external_ref.as_deref(),
            input.metadata,
            now,
            now,
        )
    }

    /// Reconstitutes a [`MemorySource`] from persistent storage while verifying invariants.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstitute(
        id: MemorySourceId,
        kind: SourceKind,
        uri: Option<&str>,
        title: Option<&str>,
        external_ref: Option<&str>,
        metadata: Value,
        created_at: DateTime<Utc>,
        updated_at: DateTime<Utc>,
    ) -> Result<Self, DomainError> {
        if updated_at < created_at {
            return Err(DomainError::Validation(
                "updated_at cannot precede created_at".to_owned(),
            ));
        }

        Ok(Self {
            id,
            kind,
            uri: validate_optional_text("uri", uri, MAX_URI_OR_TITLE_CHARS)?,
            title: validate_optional_text("title", title, MAX_URI_OR_TITLE_CHARS)?,
            external_ref: validate_optional_text("external_ref", external_ref, MAX_LABEL_CHARS)?,
            metadata: validate_metadata_object(metadata)?,
            created_at,
            updated_at,
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn creates_valid_memory_source() {
        let source = MemorySource::new(NewMemorySource {
            kind: SourceKind::Document,
            uri: Some("  file:///notes/architecture.md  ".to_owned()),
            title: Some("Architecture Notes".to_owned()),
            external_ref: Some("doc-001".to_owned()),
            metadata: json!({"author": "user"}),
        })
        .unwrap();

        assert_eq!(source.kind, SourceKind::Document);
        assert_eq!(source.uri.as_deref(), Some("file:///notes/architecture.md"));
        assert_eq!(source.title.as_deref(), Some("Architecture Notes"));
    }

    #[test]
    fn rejects_blank_optional_uri() {
        let err = MemorySource::new(NewMemorySource {
            kind: SourceKind::Manual,
            uri: Some("   ".to_owned()),
            title: None,
            external_ref: None,
            metadata: Value::Null,
        })
        .unwrap_err();

        assert!(matches!(err, DomainError::Validation(_)));
    }
}
