use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::error::DomainError;
use crate::source::MemorySourceId;
use crate::validation::{
    MAX_LABEL_CHARS, MAX_MEMORY_CONTENT_CHARS, validate_metadata_object, validate_non_empty_text,
    validate_unit_interval,
};

/// Strongly typed identifier for an authoritative memory record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MemoryId(Uuid);

impl MemoryId {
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

impl Default for MemoryId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for MemoryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Cognitive classification of a memory record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryType {
    Episodic,
    Semantic,
    Procedural,
    Preference,
    Fact,
    Working,
}

impl MemoryType {
    /// Canonical lowercase name matching PostgreSQL check constraints.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Episodic => "episodic",
            Self::Semantic => "semantic",
            Self::Procedural => "procedural",
            Self::Preference => "preference",
            Self::Fact => "fact",
            Self::Working => "working",
        }
    }
}

impl fmt::Display for MemoryType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MemoryType {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "episodic" => Ok(Self::Episodic),
            "semantic" => Ok(Self::Semantic),
            "procedural" => Ok(Self::Procedural),
            "preference" => Ok(Self::Preference),
            "fact" => Ok(Self::Fact),
            "working" => Ok(Self::Working),
            other => Err(DomainError::Validation(format!(
                "unsupported memory_type '{other}'"
            ))),
        }
    }
}

/// Validated memory content text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MemoryContent(String);

impl MemoryContent {
    /// Validates and trims memory text content.
    pub fn new(raw: &str) -> Result<Self, DomainError> {
        validate_non_empty_text("content", raw, MAX_MEMORY_CONTENT_CHARS).map(Self)
    }

    /// Returns the content slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for MemoryContent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Normalized memory salience score in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ImportanceScore(f32);

impl ImportanceScore {
    /// Validates that the importance score lies in `[0.0, 1.0]`.
    pub fn new(value: f32) -> Result<Self, DomainError> {
        validate_unit_interval("importance", value).map(Self)
    }

    /// Returns the inner scalar value.
    pub const fn value(&self) -> f32 {
        self.0
    }
}

impl Default for ImportanceScore {
    fn default() -> Self {
        Self(0.5)
    }
}

/// Normalized confidence score in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ConfidenceScore(f32);

impl ConfidenceScore {
    /// Validates that the confidence score lies in `[0.0, 1.0]`.
    pub fn new(value: f32) -> Result<Self, DomainError> {
        validate_unit_interval("confidence", value).map(Self)
    }

    /// Returns the inner scalar value.
    pub const fn value(&self) -> f32 {
        self.0
    }
}

impl Default for ConfidenceScore {
    fn default() -> Self {
        Self(1.0)
    }
}

/// Input parameters required to construct a new [`MemoryRecord`].
#[derive(Debug, Clone)]
pub struct NewMemoryRecord {
    pub memory_type: MemoryType,
    pub content: String,
    pub source: String,
    pub source_id: Option<MemorySourceId>,
    pub importance: f32,
    pub confidence: f32,
    pub metadata: Value,
}

/// Authoritative structured memory entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: MemoryId,
    pub memory_type: MemoryType,
    pub content: MemoryContent,
    pub source: String,
    pub source_id: Option<MemorySourceId>,
    pub importance: ImportanceScore,
    pub confidence: ConfidenceScore,
    pub metadata: Value,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl MemoryRecord {
    /// Creates and validates a new [`MemoryRecord`] with fresh UUID and UTC timestamps.
    pub fn new(input: NewMemoryRecord) -> Result<Self, DomainError> {
        let now = Utc::now();
        Self::reconstitute(
            MemoryId::new(),
            input.memory_type,
            &input.content,
            &input.source,
            input.source_id,
            input.importance,
            input.confidence,
            input.metadata,
            now,
            now,
        )
    }

    /// Reconstitutes a [`MemoryRecord`] from persistent storage while enforcing invariants.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstitute(
        id: MemoryId,
        memory_type: MemoryType,
        content: &str,
        source: &str,
        source_id: Option<MemorySourceId>,
        importance: f32,
        confidence: f32,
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
            memory_type,
            content: MemoryContent::new(content)?,
            source: validate_non_empty_text("source", source, MAX_LABEL_CHARS)?,
            source_id,
            importance: ImportanceScore::new(importance)?,
            confidence: ConfidenceScore::new(confidence)?,
            metadata: validate_metadata_object(metadata)?,
            created_at,
            updated_at,
        })
    }

    /// Updates memory content while refreshing `updated_at`.
    pub fn update_content(&mut self, new_content: &str) -> Result<(), DomainError> {
        self.content = MemoryContent::new(new_content)?;
        self.updated_at = Utc::now();
        Ok(())
    }

    /// Updates importance and confidence scores while refreshing `updated_at`.
    pub fn update_scores(&mut self, importance: f32, confidence: f32) -> Result<(), DomainError> {
        self.importance = ImportanceScore::new(importance)?;
        self.confidence = ConfidenceScore::new(confidence)?;
        self.updated_at = Utc::now();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn constructs_valid_memory_record() {
        let record = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Preference,
            content: "  Prefers Rust Edition 2024 for core services. ".to_owned(),
            source: "conversation".to_owned(),
            source_id: None,
            importance: 0.85,
            confidence: 0.95,
            metadata: json!({"topic": "architecture"}),
        })
        .unwrap();

        assert_eq!(record.memory_type, MemoryType::Preference);
        assert_eq!(
            record.content.as_str(),
            "Prefers Rust Edition 2024 for core services."
        );
        assert!((record.importance.value() - 0.85).abs() < f32::EPSILON);
    }

    #[test]
    fn rejects_invalid_memory_scores() {
        let err = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "Valid content".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 1.5,
            confidence: 0.8,
            metadata: Value::Null,
        })
        .unwrap_err();

        assert!(matches!(err, DomainError::Validation(_)));
    }

    #[test]
    fn parses_memory_type_from_str() {
        assert_eq!(
            MemoryType::from_str("procedural").unwrap(),
            MemoryType::Procedural
        );
        assert!(MemoryType::from_str("unknown").is_err());
    }
}
