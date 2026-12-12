use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::error::DomainError;
use crate::security::PrincipalId;
use crate::validation::validate_non_empty_text;

pub const DEFAULT_AGENT_KEY: &str = "pallavi";
pub const DEFAULT_AGENT_DISPLAY_NAME: &str = "PALLAVI";
pub const MAX_SESSION_TITLE_CHARS: usize = 200;

macro_rules! define_agent_uuid_id {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(
            Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub Uuid);

        impl $name {
            #[must_use]
            pub fn new() -> Self {
                Self(Uuid::new_v4())
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }

        impl From<Uuid> for $name {
            fn from(value: Uuid) -> Self {
                Self(value)
            }
        }

        impl From<$name> for Uuid {
            fn from(value: $name) -> Self {
                value.0
            }
        }
    };
}

define_agent_uuid_id!(
    AgentDefinitionId,
    "Strongly-typed registered agent definition identifier."
);
define_agent_uuid_id!(
    AgentSessionId,
    "Strongly-typed independent agent conversation session identifier."
);
define_agent_uuid_id!(
    AgentMessageId,
    "Strongly-typed persisted session message identifier."
);
define_agent_uuid_id!(
    AgentRunId,
    "Strongly-typed durable agent execution run identifier."
);
define_agent_uuid_id!(
    AgentRunEventId,
    "Strongly-typed immutable execution event identifier."
);
define_agent_uuid_id!(
    AgentRunCheckpointId,
    "Strongly-typed durable execution checkpoint identifier."
);

/// Lifecycle state of an [`AgentDefinition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentStatus {
    Active,
    Disabled,
}

impl AgentStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Disabled => "disabled",
        }
    }
}

impl FromStr for AgentStatus {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "active" => Ok(Self::Active),
            "disabled" => Ok(Self::Disabled),
            other => Err(DomainError::Validation(format!(
                "unsupported agent_status '{other}'"
            ))),
        }
    }
}

/// Lifecycle state of an independent [`AgentSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentSessionStatus {
    Active,
    Closed,
}

impl AgentSessionStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Closed => "closed",
        }
    }
}

impl FromStr for AgentSessionStatus {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "active" => Ok(Self::Active),
            "closed" => Ok(Self::Closed),
            other => Err(DomainError::Validation(format!(
                "unsupported agent session status '{other}'"
            ))),
        }
    }
}

/// Author role for an [`AgentMessage`].
///
/// `System` and `Tool` variants prepare the type system for M07.2–M07.4 without enabling tool execution yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentMessageRole {
    User,
    Assistant,
    System,
    Tool,
}

impl AgentMessageRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::System => "system",
            Self::Tool => "tool",
        }
    }
}

impl FromStr for AgentMessageRole {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "system" => Ok(Self::System),
            "tool" => Ok(Self::Tool),
            other => Err(DomainError::Validation(format!(
                "unsupported agent message role '{other}'"
            ))),
        }
    }
}

/// Authoritative state machine for an [`AgentRun`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentRunStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
    Interrupted,
}

impl AgentRunStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Interrupted => "interrupted",
        }
    }

    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Queued | Self::Running)
    }

    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }

    #[must_use]
    pub const fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (
                Self::Queued,
                Self::Running | Self::Failed | Self::Cancelled | Self::Interrupted
            ) | (
                Self::Running,
                Self::Completed | Self::Failed | Self::Cancelled | Self::Interrupted
            ) | (Self::Interrupted, Self::Queued | Self::Cancelled)
        )
    }

    pub fn transition_to(self, next: Self) -> Result<Self, DomainError> {
        if self.can_transition_to(next) {
            Ok(next)
        } else {
            Err(DomainError::InvalidStateTransition(format!(
                "invalid agent run status transition '{}' -> '{}'",
                self.as_str(),
                next.as_str()
            )))
        }
    }
}

impl FromStr for AgentRunStatus {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "completed" => Ok(Self::Completed),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            "interrupted" => Ok(Self::Interrupted),
            other => Err(DomainError::Validation(format!(
                "unsupported agent run status '{other}'"
            ))),
        }
    }
}

/// Persisted immutable execution event kinds for `agent_run_events`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AgentRunEventType {
    #[serde(rename = "run.queued")]
    RunQueued,
    #[serde(rename = "run.started")]
    RunStarted,
    #[serde(rename = "run.resumed")]
    RunResumed,
    #[serde(rename = "message.started")]
    MessageStarted,
    #[serde(rename = "message.delta")]
    MessageDelta,
    #[serde(rename = "message.completed")]
    MessageCompleted,
    #[serde(rename = "run.completed")]
    RunCompleted,
    #[serde(rename = "run.failed")]
    RunFailed,
    #[serde(rename = "run.cancelled")]
    RunCancelled,
    #[serde(rename = "run.interrupted")]
    RunInterrupted,
    #[serde(rename = "run.unsupported_output")]
    RunUnsupportedOutput,
}

impl AgentRunEventType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RunQueued => "run.queued",
            Self::RunStarted => "run.started",
            Self::RunResumed => "run.resumed",
            Self::MessageStarted => "message.started",
            Self::MessageDelta => "message.delta",
            Self::MessageCompleted => "message.completed",
            Self::RunCompleted => "run.completed",
            Self::RunFailed => "run.failed",
            Self::RunCancelled => "run.cancelled",
            Self::RunInterrupted => "run.interrupted",
            Self::RunUnsupportedOutput => "run.unsupported_output",
        }
    }

    #[must_use]
    pub const fn is_terminal_run_event(self) -> bool {
        matches!(
            self,
            Self::RunCompleted | Self::RunFailed | Self::RunCancelled | Self::RunInterrupted
        )
    }
}

impl FromStr for AgentRunEventType {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "run.queued" => Ok(Self::RunQueued),
            "run.started" => Ok(Self::RunStarted),
            "run.resumed" => Ok(Self::RunResumed),
            "message.started" => Ok(Self::MessageStarted),
            "message.delta" => Ok(Self::MessageDelta),
            "message.completed" => Ok(Self::MessageCompleted),
            "run.completed" => Ok(Self::RunCompleted),
            "run.failed" => Ok(Self::RunFailed),
            "run.cancelled" => Ok(Self::RunCancelled),
            "run.interrupted" => Ok(Self::RunInterrupted),
            "run.unsupported_output" => Ok(Self::RunUnsupportedOutput),
            other => Err(DomainError::Validation(format!(
                "unsupported agent run event type '{other}'"
            ))),
        }
    }
}

/// Durable execution checkpoint stages inside an [`AgentRun`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPhase {
    RunCreated,
    InputPersisted,
    ContextPrepared,
    ModelRequestStarted,
    ModelStreaming,
    AssistantMessagePersisted,
    RunCompleted,
    RunFailed,
    RunCancelled,
    RunInterrupted,
}

impl ExecutionPhase {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RunCreated => "run_created",
            Self::InputPersisted => "input_persisted",
            Self::ContextPrepared => "context_prepared",
            Self::ModelRequestStarted => "model_request_started",
            Self::ModelStreaming => "model_streaming",
            Self::AssistantMessagePersisted => "assistant_message_persisted",
            Self::RunCompleted => "run_completed",
            Self::RunFailed => "run_failed",
            Self::RunCancelled => "run_cancelled",
            Self::RunInterrupted => "run_interrupted",
        }
    }
}

impl FromStr for ExecutionPhase {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "run_created" => Ok(Self::RunCreated),
            "input_persisted" => Ok(Self::InputPersisted),
            "context_prepared" => Ok(Self::ContextPrepared),
            "model_request_started" => Ok(Self::ModelRequestStarted),
            "model_streaming" => Ok(Self::ModelStreaming),
            "assistant_message_persisted" => Ok(Self::AssistantMessagePersisted),
            "run_completed" => Ok(Self::RunCompleted),
            "run_failed" => Ok(Self::RunFailed),
            "run_cancelled" => Ok(Self::RunCancelled),
            "run_interrupted" => Ok(Self::RunInterrupted),
            other => Err(DomainError::Validation(format!(
                "unsupported execution phase '{other}'"
            ))),
        }
    }
}

/// Registered agent runtime entry (neutral definition in M07.1; personality deferred to M07.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentDefinition {
    pub id: AgentDefinitionId,
    pub agent_key: String,
    pub display_name: String,
    pub status: AgentStatus,
    pub config_version: i32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Principal-owned independent agent session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSession {
    pub id: AgentSessionId,
    pub principal_id: PrincipalId,
    pub agent_definition_id: AgentDefinitionId,
    pub title: Option<String>,
    pub status: AgentSessionStatus,
    pub next_message_sequence: i64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub last_activity_at: DateTime<Utc>,
}

impl AgentSession {
    /// Verifies that `caller` owns this session and returns `Conflict`/`Forbidden` cleanly otherwise.
    pub fn ensure_owned_by(&self, caller: PrincipalId) -> Result<(), DomainError> {
        if self.principal_id != caller {
            return Err(DomainError::Conflict(
                "session does not belong to authenticated principal".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn ensure_active(&self) -> Result<(), DomainError> {
        if self.status != AgentSessionStatus::Active {
            return Err(DomainError::InvalidStateTransition(format!(
                "session {} is '{}' and cannot accept new runs",
                self.id,
                self.status.as_str()
            )));
        }
        Ok(())
    }
}

/// Single persisted conversation message scoped strictly to one session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentMessage {
    pub id: AgentMessageId,
    pub session_id: AgentSessionId,
    pub run_id: AgentRunId,
    pub attempt_number: i32,
    pub role: AgentMessageRole,
    pub content: String,
    pub message_sequence: i64,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub input_tokens: Option<i32>,
    pub output_tokens: Option<i32>,
    pub finish_reason: Option<String>,
    pub created_at: DateTime<Utc>,
}

/// Persistent sequential agent run tied to a single session attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentRun {
    pub id: AgentRunId,
    pub session_id: AgentSessionId,
    pub requesting_principal_id: PrincipalId,
    pub agent_definition_id: AgentDefinitionId,
    pub status: AgentRunStatus,
    pub provider: String,
    pub model: String,
    pub attempt_number: i32,
    pub worker_instance_id: Option<String>,
    pub next_event_sequence: i64,
    pub last_heartbeat_at: Option<DateTime<Utc>>,
    pub started_at: Option<DateTime<Utc>>,
    pub completed_at: Option<DateTime<Utc>>,
    pub failure_code: Option<String>,
    pub failure_message: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Immutable run-scoped execution event persisted for durable SSE streaming & replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentRunEvent {
    pub id: AgentRunEventId,
    pub run_id: AgentRunId,
    pub sequence_number: i64,
    pub event_type: AgentRunEventType,
    pub payload: Value,
    pub created_at: DateTime<Utc>,
}

/// Versioned durable recovery checkpoint for an [`AgentRun`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentRunCheckpoint {
    pub id: AgentRunCheckpointId,
    pub run_id: AgentRunId,
    pub attempt_number: i32,
    pub checkpoint_version: i32,
    pub execution_phase: ExecutionPhase,
    pub last_event_sequence: i64,
    pub message_cursor: i64,
    pub state_snapshot: Value,
    pub created_at: DateTime<Utc>,
}

/// Validates and trims an optional session title.
pub fn validate_session_title(raw: Option<&str>) -> Result<Option<String>, DomainError> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(title) => Ok(Some(validate_non_empty_text(
            "session_title",
            title,
            MAX_SESSION_TITLE_CHARS,
        )?)),
        None => Ok(None),
    }
}

/// Validates non-empty user message text against the runtime character limit.
pub fn validate_agent_input_text(raw: &str, max_chars: usize) -> Result<String, DomainError> {
    validate_non_empty_text("input", raw, max_chars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_status_state_machine_enforces_valid_transitions_and_rejects_terminal_mutations() {
        assert_eq!(
            AgentRunStatus::Queued
                .transition_to(AgentRunStatus::Running)
                .unwrap(),
            AgentRunStatus::Running
        );
        assert_eq!(
            AgentRunStatus::Running
                .transition_to(AgentRunStatus::Completed)
                .unwrap(),
            AgentRunStatus::Completed
        );
        assert_eq!(
            AgentRunStatus::Interrupted
                .transition_to(AgentRunStatus::Queued)
                .unwrap(),
            AgentRunStatus::Queued
        );
        assert_eq!(
            AgentRunStatus::Interrupted
                .transition_to(AgentRunStatus::Cancelled)
                .unwrap(),
            AgentRunStatus::Cancelled
        );

        assert!(
            AgentRunStatus::Completed
                .transition_to(AgentRunStatus::Running)
                .is_err()
        );
        assert!(
            AgentRunStatus::Cancelled
                .transition_to(AgentRunStatus::Queued)
                .is_err()
        );
        assert!(
            AgentRunStatus::Failed
                .transition_to(AgentRunStatus::Completed)
                .is_err()
        );
        assert!(
            AgentRunStatus::Queued
                .transition_to(AgentRunStatus::Completed)
                .is_err()
        );
    }

    #[test]
    fn validates_agent_input_and_session_ownership() {
        assert!(validate_agent_input_text("   ", 20_000).is_err());
        assert!(validate_agent_input_text("hello world", 5).is_err());
        assert_eq!(
            validate_agent_input_text("  Hello PALLAVI  ", 100).unwrap(),
            "Hello PALLAVI"
        );
        assert_eq!(
            validate_session_title(Some("  Session Alpha  ")).unwrap(),
            Some("Session Alpha".to_owned())
        );

        let owner = PrincipalId::new();
        let other = PrincipalId::new();
        let now = Utc::now();
        let session = AgentSession {
            id: AgentSessionId::new(),
            principal_id: owner,
            agent_definition_id: AgentDefinitionId::new(),
            title: None,
            status: AgentSessionStatus::Active,
            next_message_sequence: 1,
            created_at: now,
            updated_at: now,
            last_activity_at: now,
        };
        assert!(session.ensure_owned_by(owner).is_ok());
        assert!(session.ensure_owned_by(other).is_err());
        assert!(session.ensure_active().is_ok());

        let mut closed = session;
        closed.status = AgentSessionStatus::Closed;
        assert!(closed.ensure_active().is_err());
    }

    #[test]
    fn rejects_invalid_phase_and_event_strings() {
        assert!(ExecutionPhase::from_str("unknown_phase").is_err());
        assert!(AgentRunEventType::from_str("message.bogus").is_err());
        assert_eq!(
            AgentRunEventType::from_str("message.delta").unwrap(),
            AgentRunEventType::MessageDelta
        );
        assert!(AgentRunEventType::RunCompleted.is_terminal_run_event());
        assert!(!AgentRunEventType::MessageDelta.is_terminal_run_event());
    }
}
