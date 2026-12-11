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

/// Lifecycle state of an authoritative memory record in PostgreSQL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MemoryLifecycleStatus {
    #[default]
    Active,
    Superseded,
    Archived,
}

impl MemoryLifecycleStatus {
    /// Canonical lowercase name matching PostgreSQL check constraints.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Superseded => "superseded",
            Self::Archived => "archived",
        }
    }
}

impl fmt::Display for MemoryLifecycleStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MemoryLifecycleStatus {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "active" => Ok(Self::Active),
            "superseded" => Ok(Self::Superseded),
            "archived" => Ok(Self::Archived),
            other => Err(DomainError::Validation(format!(
                "unsupported lifecycle_status '{other}'"
            ))),
        }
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

/// Input parameters required to create a new version superseding an existing [`MemoryRecord`].
#[derive(Debug, Clone)]
pub struct NewVersionInput {
    pub memory_type: Option<MemoryType>,
    pub content: String,
    pub source: String,
    pub source_id: Option<MemorySourceId>,
    pub importance: Option<f32>,
    pub confidence: Option<f32>,
    pub metadata: Value,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
    pub old_valid_until: Option<DateTime<Utc>>,
    pub supersession_reason: Option<String>,
}

/// Authoritative structured memory entity with temporal validity and version lineage.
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
    pub lifecycle_status: MemoryLifecycleStatus,
    pub lineage_id: MemoryId,
    pub version: i32,
    pub supersedes_memory_id: Option<MemoryId>,
    pub superseded_by_memory_id: Option<MemoryId>,
    pub recorded_at: DateTime<Utc>,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
    pub superseded_at: Option<DateTime<Utc>>,
    pub archived_at: Option<DateTime<Utc>>,
    pub supersession_reason: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl MemoryRecord {
    /// Creates and validates a new active v1 [`MemoryRecord`] with fresh UUID and UTC timestamps.
    pub fn new(input: NewMemoryRecord) -> Result<Self, DomainError> {
        let now = Utc::now();
        let id = MemoryId::new();
        Self::reconstitute_versioned(
            id,
            input.memory_type,
            &input.content,
            &input.source,
            input.source_id,
            input.importance,
            input.confidence,
            input.metadata,
            MemoryLifecycleStatus::Active,
            id,
            1,
            None,
            None,
            now,
            None,
            None,
            None,
            None,
            None,
            now,
            now,
        )
    }

    /// Attaches optional explicit valid-time bounds without fabricating unknown dates.
    pub fn with_valid_time(
        mut self,
        valid_from: Option<DateTime<Utc>>,
        valid_until: Option<DateTime<Utc>>,
    ) -> Result<Self, DomainError> {
        validate_valid_time_bounds(valid_from, valid_until)?;
        self.valid_from = valid_from;
        self.valid_until = valid_until;
        Ok(self)
    }

    /// Reconstitutes a legacy non-versioned row (active v1) while enforcing invariants.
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
        Self::reconstitute_versioned(
            id,
            memory_type,
            content,
            source,
            source_id,
            importance,
            confidence,
            metadata,
            MemoryLifecycleStatus::Active,
            id,
            1,
            None,
            None,
            created_at,
            None,
            None,
            None,
            None,
            None,
            created_at,
            updated_at,
        )
    }

    /// Reconstitutes a [`MemoryRecord`] with full lifecycle and temporal metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstitute_versioned(
        id: MemoryId,
        memory_type: MemoryType,
        content: &str,
        source: &str,
        source_id: Option<MemorySourceId>,
        importance: f32,
        confidence: f32,
        metadata: Value,
        lifecycle_status: MemoryLifecycleStatus,
        lineage_id: MemoryId,
        version: i32,
        supersedes_memory_id: Option<MemoryId>,
        superseded_by_memory_id: Option<MemoryId>,
        recorded_at: DateTime<Utc>,
        valid_from: Option<DateTime<Utc>>,
        valid_until: Option<DateTime<Utc>>,
        superseded_at: Option<DateTime<Utc>>,
        archived_at: Option<DateTime<Utc>>,
        supersession_reason: Option<String>,
        created_at: DateTime<Utc>,
        updated_at: DateTime<Utc>,
    ) -> Result<Self, DomainError> {
        if updated_at < created_at {
            return Err(DomainError::Validation(
                "updated_at cannot precede created_at".to_owned(),
            ));
        }
        if version < 1 {
            return Err(DomainError::Validation(
                "memory version must be at least 1".to_owned(),
            ));
        }
        if supersedes_memory_id == Some(id) || superseded_by_memory_id == Some(id) {
            return Err(DomainError::Validation(
                "memory cannot supersede itself".to_owned(),
            ));
        }
        validate_valid_time_bounds(valid_from, valid_until)?;
        if lifecycle_status == MemoryLifecycleStatus::Superseded && superseded_at.is_none() {
            return Err(DomainError::Validation(
                "superseded memory must record superseded_at".to_owned(),
            ));
        }
        if lifecycle_status == MemoryLifecycleStatus::Archived && archived_at.is_none() {
            return Err(DomainError::Validation(
                "archived memory must record archived_at".to_owned(),
            ));
        }
        let cleaned_reason = supersession_reason
            .map(|r| r.trim().to_owned())
            .filter(|r| !r.is_empty());

        Ok(Self {
            id,
            memory_type,
            content: MemoryContent::new(content)?,
            source: validate_non_empty_text("source", source, MAX_LABEL_CHARS)?,
            source_id,
            importance: ImportanceScore::new(importance)?,
            confidence: ConfidenceScore::new(confidence)?,
            metadata: validate_metadata_object(metadata)?,
            lifecycle_status,
            lineage_id,
            version,
            supersedes_memory_id,
            superseded_by_memory_id,
            recorded_at,
            valid_from,
            valid_until,
            superseded_at,
            archived_at,
            supersession_reason: cleaned_reason,
            created_at,
            updated_at,
        })
    }

    /// Returns `true` when this memory is currently active and eligible for default semantic retrieval.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        matches!(self.lifecycle_status, MemoryLifecycleStatus::Active)
    }

    /// Returns `true` when this record represents historical or non-active memory state.
    #[must_use]
    pub const fn is_historical(&self) -> bool {
        !self.is_active()
    }

    /// Evaluates whether explicit valid-time bounds include `at` (unknown bounds remain open).
    #[must_use]
    pub fn is_valid_at(&self, at: DateTime<Utc>) -> bool {
        let after_start = self.valid_from.is_none_or(|start| at >= start);
        let before_end = self.valid_until.is_none_or(|end| at <= end);
        after_start && before_end
    }

    /// Creates a new active version and updates this record into `superseded` state atomically in domain memory.
    pub fn supersede_with_new_version(
        &mut self,
        input: NewVersionInput,
    ) -> Result<Self, DomainError> {
        if !self.is_active() {
            return Err(DomainError::Validation(format!(
                "cannot supersede memory {} in '{}' lifecycle state",
                self.id,
                self.lifecycle_status.as_str()
            )));
        }

        let now = Utc::now();
        let next_version = self
            .version
            .checked_add(1)
            .ok_or_else(|| DomainError::Validation("memory version overflow".to_owned()))?;
        let cleaned_reason = input
            .supersession_reason
            .map(|r| r.trim().to_owned())
            .filter(|r| !r.is_empty());

        if let Some(reason) = &cleaned_reason
            && reason.chars().count() > 512
        {
            return Err(DomainError::Validation(
                "supersession_reason cannot exceed 512 characters".to_owned(),
            ));
        }

        validate_valid_time_bounds(self.valid_from, input.old_valid_until.or(self.valid_until))?;
        let new_id = MemoryId::new();
        let new_record = Self::reconstitute_versioned(
            new_id,
            input.memory_type.unwrap_or(self.memory_type),
            &input.content,
            &input.source,
            input.source_id,
            input.importance.unwrap_or_else(|| self.importance.value()),
            input.confidence.unwrap_or_else(|| self.confidence.value()),
            input.metadata,
            MemoryLifecycleStatus::Active,
            self.lineage_id,
            next_version,
            Some(self.id),
            None,
            now,
            input.valid_from,
            input.valid_until,
            None,
            None,
            None,
            now,
            now,
        )?;

        self.lifecycle_status = MemoryLifecycleStatus::Superseded;
        self.superseded_at = Some(now);
        self.superseded_by_memory_id = Some(new_id);
        if let Some(end) = input.old_valid_until {
            self.valid_until = Some(end);
        }
        self.supersession_reason = cleaned_reason;
        self.updated_at = now;

        Ok(new_record)
    }

    /// Transitions an active memory into `archived` state without deleting historical records.
    pub fn archive(&mut self) -> Result<(), DomainError> {
        if self.lifecycle_status == MemoryLifecycleStatus::Superseded {
            return Err(DomainError::Validation(
                "cannot archive an already superseded memory version".to_owned(),
            ));
        }
        let now = Utc::now();
        self.lifecycle_status = MemoryLifecycleStatus::Archived;
        if self.archived_at.is_none() {
            self.archived_at = Some(now);
        }
        self.updated_at = now;
        Ok(())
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

fn validate_valid_time_bounds(
    valid_from: Option<DateTime<Utc>>,
    valid_until: Option<DateTime<Utc>>,
) -> Result<(), DomainError> {
    if let (Some(start), Some(end)) = (valid_from, valid_until)
        && end < start
    {
        return Err(DomainError::Validation(
            "valid_until cannot precede valid_from".to_owned(),
        ));
    }
    Ok(())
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

    #[test]
    fn supersedes_archives_and_validates_temporal_bounds() {
        let mut v1 = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Preference,
            content: "I prefer Python for backend development.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.8,
            confidence: 0.9,
            metadata: json!({}),
        })
        .unwrap();
        assert_eq!(v1.lifecycle_status, MemoryLifecycleStatus::Active);
        assert_eq!(v1.version, 1);
        assert_eq!(v1.lineage_id, v1.id);
        assert!(v1.valid_from.is_none());
        assert!(v1.valid_until.is_none());

        let valid_start = Utc::now() - chrono::Duration::days(1);
        let v2 = v1
            .supersede_with_new_version(NewVersionInput {
                memory_type: None,
                content: "I now prefer Rust for backend development.".to_owned(),
                source: "manual".to_owned(),
                source_id: None,
                importance: Some(0.95),
                confidence: Some(1.0),
                metadata: json!({"tags": ["rust"]}),
                valid_from: Some(valid_start),
                valid_until: None,
                old_valid_until: Some(valid_start),
                supersession_reason: Some("Preference shifted to Rust".to_owned()),
            })
            .unwrap();

        assert_eq!(v1.lifecycle_status, MemoryLifecycleStatus::Superseded);
        assert_eq!(v1.superseded_by_memory_id, Some(v2.id));
        assert!(v1.superseded_at.is_some());
        assert_eq!(v1.valid_until, Some(valid_start));

        assert_eq!(v2.lifecycle_status, MemoryLifecycleStatus::Active);
        assert_eq!(v2.version, 2);
        assert_eq!(v2.lineage_id, v1.lineage_id);
        assert_eq!(v2.supersedes_memory_id, Some(v1.id));
        assert_eq!(v2.valid_from, Some(valid_start));
        assert!(v2.valid_until.is_none());

        // Cannot supersede an already superseded version.
        assert!(
            v1.supersede_with_new_version(NewVersionInput {
                memory_type: None,
                content: "Another branch".to_owned(),
                source: "manual".to_owned(),
                source_id: None,
                importance: None,
                confidence: None,
                metadata: json!({}),
                valid_from: None,
                valid_until: None,
                old_valid_until: None,
                supersession_reason: None,
            })
            .is_err()
        );
    }
}
