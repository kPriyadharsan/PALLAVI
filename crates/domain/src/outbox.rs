use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::error::DomainError;
use crate::memory::{MemoryId, MemoryRecord};
use crate::source::MemorySourceId;
use crate::validation::validate_metadata_object;

/// Default maximum retry attempts before an outbox event moves to `dead_letter`.
pub const DEFAULT_OUTBOX_MAX_ATTEMPTS: i32 = 5;

/// Strongly typed identifier for a durable transactional outbox event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OutboxEventId(Uuid);

impl OutboxEventId {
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

impl Default for OutboxEventId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for OutboxEventId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Aggregate category targeted by an outbox event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutboxAggregateType {
    Memory,
    MemorySource,
}

impl OutboxAggregateType {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Memory => "memory",
            Self::MemorySource => "memory_source",
        }
    }
}

impl fmt::Display for OutboxAggregateType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OutboxAggregateType {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "memory" => Ok(Self::Memory),
            "memory_source" => Ok(Self::MemorySource),
            other => Err(DomainError::Validation(format!(
                "unsupported outbox aggregate_type '{other}'"
            ))),
        }
    }
}

/// Domain event names emitted to the transactional outbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OutboxEventType {
    #[serde(rename = "memory.created")]
    MemoryCreated,
    #[serde(rename = "memory.superseded")]
    MemorySuperseded,
    #[serde(rename = "memory.archived")]
    MemoryArchived,
    #[serde(rename = "memory.deleted")]
    MemoryDeleted,
}

impl OutboxEventType {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::MemoryCreated => "memory.created",
            Self::MemorySuperseded => "memory.superseded",
            Self::MemoryArchived => "memory.archived",
            Self::MemoryDeleted => "memory.deleted",
        }
    }
}

impl fmt::Display for OutboxEventType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OutboxEventType {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "memory.created" => Ok(Self::MemoryCreated),
            "memory.superseded" => Ok(Self::MemorySuperseded),
            "memory.archived" => Ok(Self::MemoryArchived),
            "memory.deleted" => Ok(Self::MemoryDeleted),
            other => Err(DomainError::Validation(format!(
                "unsupported outbox event_type '{other}'"
            ))),
        }
    }
}

/// Processing lifecycle status for durable outbox events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutboxStatus {
    Pending,
    Processing,
    Processed,
    Failed,
    DeadLetter,
}

impl OutboxStatus {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Processing => "processing",
            Self::Processed => "processed",
            Self::Failed => "failed",
            Self::DeadLetter => "dead_letter",
        }
    }
}

impl fmt::Display for OutboxStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OutboxStatus {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "pending" => Ok(Self::Pending),
            "processing" => Ok(Self::Processing),
            "processed" => Ok(Self::Processed),
            "failed" => Ok(Self::Failed),
            "dead_letter" => Ok(Self::DeadLetter),
            other => Err(DomainError::Validation(format!(
                "unsupported outbox status '{other}'"
            ))),
        }
    }
}

/// Durable transactional outbox event bridging authoritative PostgreSQL changes to future workers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutboxEvent {
    pub id: OutboxEventId,
    pub aggregate_type: OutboxAggregateType,
    pub aggregate_id: Uuid,
    pub event_type: OutboxEventType,
    pub payload: Value,
    pub status: OutboxStatus,
    pub attempts: i32,
    pub max_attempts: i32,
    pub locked_by: Option<String>,
    pub locked_until: Option<DateTime<Utc>>,
    pub available_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
    pub processed_at: Option<DateTime<Utc>>,
    pub last_error: Option<String>,
}

impl OutboxEvent {
    /// Builds an idempotent `memory.created` outbox event for a newly persisted [`MemoryRecord`].
    pub fn memory_created(memory: &MemoryRecord) -> Self {
        let now = Utc::now();
        Self {
            id: OutboxEventId::new(),
            aggregate_type: OutboxAggregateType::Memory,
            aggregate_id: memory.id.as_uuid(),
            event_type: OutboxEventType::MemoryCreated,
            payload: json!({
                "event_version": 1,
                "memory_id": memory.id.as_uuid(),
                "memory_type": memory.memory_type.as_str(),
                "source": memory.source,
                "source_id": memory.source_id.map(|id| id.as_uuid()),
                "occurred_at": now,
            }),
            status: OutboxStatus::Pending,
            attempts: 0,
            max_attempts: DEFAULT_OUTBOX_MAX_ATTEMPTS,
            locked_by: None,
            locked_until: None,
            available_at: now,
            created_at: now,
            processed_at: None,
            last_error: None,
        }
    }

    /// Builds an idempotent `memory.superseded` outbox event to prune an outdated version from active Qdrant search.
    pub fn memory_superseded(
        superseded_memory_id: MemoryId,
        source_id: Option<MemorySourceId>,
        superseded_by_memory_id: MemoryId,
        reason: Option<&str>,
    ) -> Self {
        let now = Utc::now();
        Self {
            id: OutboxEventId::new(),
            aggregate_type: OutboxAggregateType::Memory,
            aggregate_id: superseded_memory_id.as_uuid(),
            event_type: OutboxEventType::MemorySuperseded,
            payload: json!({
                "event_version": 1,
                "memory_id": superseded_memory_id.as_uuid(),
                "source_id": source_id.map(|id| id.as_uuid()),
                "superseded_by_memory_id": superseded_by_memory_id.as_uuid(),
                "supersession_reason": reason,
                "occurred_at": now,
            }),
            status: OutboxStatus::Pending,
            attempts: 0,
            max_attempts: DEFAULT_OUTBOX_MAX_ATTEMPTS,
            locked_by: None,
            locked_until: None,
            available_at: now,
            created_at: now,
            processed_at: None,
            last_error: None,
        }
    }

    /// Builds an idempotent `memory.archived` outbox event to remove an archived memory from active Qdrant search.
    pub fn memory_archived(memory_id: MemoryId, source_id: Option<MemorySourceId>) -> Self {
        let now = Utc::now();
        Self {
            id: OutboxEventId::new(),
            aggregate_type: OutboxAggregateType::Memory,
            aggregate_id: memory_id.as_uuid(),
            event_type: OutboxEventType::MemoryArchived,
            payload: json!({
                "event_version": 1,
                "memory_id": memory_id.as_uuid(),
                "source_id": source_id.map(|id| id.as_uuid()),
                "occurred_at": now,
            }),
            status: OutboxStatus::Pending,
            attempts: 0,
            max_attempts: DEFAULT_OUTBOX_MAX_ATTEMPTS,
            locked_by: None,
            locked_until: None,
            available_at: now,
            created_at: now,
            processed_at: None,
            last_error: None,
        }
    }

    /// Builds an idempotent `memory.deleted` outbox event for a deleted [`MemoryId`].
    pub fn memory_deleted(memory_id: MemoryId, source_id: Option<MemorySourceId>) -> Self {
        let now = Utc::now();
        Self {
            id: OutboxEventId::new(),
            aggregate_type: OutboxAggregateType::Memory,
            aggregate_id: memory_id.as_uuid(),
            event_type: OutboxEventType::MemoryDeleted,
            payload: json!({
                "event_version": 1,
                "memory_id": memory_id.as_uuid(),
                "source_id": source_id.map(|id| id.as_uuid()),
                "occurred_at": now,
            }),
            status: OutboxStatus::Pending,
            attempts: 0,
            max_attempts: DEFAULT_OUTBOX_MAX_ATTEMPTS,
            locked_by: None,
            locked_until: None,
            available_at: now,
            created_at: now,
            processed_at: None,
            last_error: None,
        }
    }

    /// Reconstitutes an [`OutboxEvent`] from persistence while verifying invariants.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstitute(
        id: OutboxEventId,
        aggregate_type: OutboxAggregateType,
        aggregate_id: Uuid,
        event_type: OutboxEventType,
        payload: Value,
        status: OutboxStatus,
        attempts: i32,
        max_attempts: i32,
        locked_by: Option<String>,
        locked_until: Option<DateTime<Utc>>,
        available_at: DateTime<Utc>,
        created_at: DateTime<Utc>,
        processed_at: Option<DateTime<Utc>>,
        last_error: Option<String>,
    ) -> Result<Self, DomainError> {
        if attempts < 0 {
            return Err(DomainError::Validation(
                "outbox event attempts cannot be negative".to_owned(),
            ));
        }
        if max_attempts < 1 {
            return Err(DomainError::Validation(
                "outbox event max_attempts must be at least 1".to_owned(),
            ));
        }
        Ok(Self {
            id,
            aggregate_type,
            aggregate_id,
            event_type,
            payload: validate_metadata_object(payload)?,
            status,
            attempts,
            max_attempts,
            locked_by,
            locked_until,
            available_at,
            created_at,
            processed_at,
            last_error,
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::memory::{MemoryType, NewMemoryRecord};

    #[test]
    fn builds_memory_created_and_deleted_outbox_events() {
        let memory = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "PALLAVI persists outbox events transactionally.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.9,
            confidence: 1.0,
            metadata: json!({}),
        })
        .unwrap();

        let created_event = OutboxEvent::memory_created(&memory);
        assert_eq!(created_event.event_type, OutboxEventType::MemoryCreated);
        assert_eq!(created_event.aggregate_id, memory.id.as_uuid());
        assert_eq!(created_event.status, OutboxStatus::Pending);
        assert_eq!(created_event.attempts, 0);
        assert_eq!(created_event.max_attempts, DEFAULT_OUTBOX_MAX_ATTEMPTS);
        assert!(created_event.locked_by.is_none());
        assert!(created_event.locked_until.is_none());

        let deleted_event = OutboxEvent::memory_deleted(memory.id, None);
        assert_eq!(deleted_event.event_type, OutboxEventType::MemoryDeleted);
        assert_eq!(deleted_event.aggregate_id, memory.id.as_uuid());
        assert_eq!(
            OutboxStatus::from_str("dead_letter").unwrap(),
            OutboxStatus::DeadLetter
        );
    }
}
