use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::analysis::{
    AnalysisConfidence, AnalysisEvidence, MemoryComparisonClassification, RecommendedReviewAction,
    TemporalRelationship,
};
use crate::document::sha256_hex;
use crate::error::DomainError;
use crate::memory::{MemoryId, MemoryRecord};
use crate::security::{AuthenticatedPrincipal, PrincipalId, PrincipalType};
use crate::validation::{MAX_LABEL_CHARS, MAX_MEMORY_CONTENT_CHARS, validate_non_empty_text};

/// Strongly typed identifier for a persistent [`MemoryReview`] record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MemoryReviewId(Uuid);

impl MemoryReviewId {
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }

    pub const fn from_uuid(id: Uuid) -> Self {
        Self(id)
    }

    pub const fn as_uuid(&self) -> Uuid {
        self.0
    }
}

impl Default for MemoryReviewId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for MemoryReviewId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Strongly typed identifier for a confirmed durable [`MemoryRelationship`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MemoryRelationshipId(Uuid);

impl MemoryRelationshipId {
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }

    pub const fn from_uuid(id: Uuid) -> Self {
        Self(id)
    }

    pub const fn as_uuid(&self) -> Uuid {
        self.0
    }
}

impl Default for MemoryRelationshipId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for MemoryRelationshipId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Canonical, order-independent pair `(low, high)` preventing symmetric duplicate/cycle mismatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OrderedMemoryPair {
    pub low_id: MemoryId,
    pub high_id: MemoryId,
}

impl OrderedMemoryPair {
    /// Normalizes two memory IDs in deterministic UUID byte order, rejecting self-links.
    pub fn new(first: MemoryId, second: MemoryId) -> Result<Self, DomainError> {
        if first == second {
            return Err(DomainError::Validation(
                "memory review or relationship cannot reference the same memory twice".to_owned(),
            ));
        }
        if first.as_uuid() < second.as_uuid() {
            Ok(Self {
                low_id: first,
                high_id: second,
            })
        } else {
            Ok(Self {
                low_id: second,
                high_id: first,
            })
        }
    }
}

/// Persistent lifecycle state of a detected suggestion review.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryReviewStatus {
    Pending,
    Confirmed,
    Dismissed,
    Resolved,
    Stale,
}

impl MemoryReviewStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Confirmed => "confirmed",
            Self::Dismissed => "dismissed",
            Self::Resolved => "resolved",
            Self::Stale => "stale",
        }
    }

    /// Pending reviews can always be resolved; confirmed reviews also allow explicit follow-up archival/versioning.
    #[must_use]
    pub const fn is_actionable(self) -> bool {
        matches!(self, Self::Pending | Self::Confirmed)
    }
}

impl fmt::Display for MemoryReviewStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MemoryReviewStatus {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "pending" => Ok(Self::Pending),
            "confirmed" => Ok(Self::Confirmed),
            "dismissed" => Ok(Self::Dismissed),
            "resolved" => Ok(Self::Resolved),
            "stale" => Ok(Self::Stale),
            other => Err(DomainError::Validation(format!(
                "unsupported memory_review status '{other}'"
            ))),
        }
    }
}

/// Explicit review resolution decision chosen by a human or future authorized agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryReviewDecision {
    ConfirmedDuplicate,
    PotentialConflictConfirmed,
    HistoricalChangeConfirmed,
    PreserveBoth,
    Dismissed,
    ArchiveRedundantMemory,
    CreateNewVersion,
}

impl MemoryReviewDecision {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConfirmedDuplicate => "confirmed_duplicate",
            Self::PotentialConflictConfirmed => "potential_conflict_confirmed",
            Self::HistoricalChangeConfirmed => "historical_change_confirmed",
            Self::PreserveBoth => "preserve_both",
            Self::Dismissed => "dismissed",
            Self::ArchiveRedundantMemory => "archive_redundant_memory",
            Self::CreateNewVersion => "create_new_version",
        }
    }

    /// Resulting [`MemoryReviewStatus`] after applying this decision.
    #[must_use]
    pub const fn target_status(self) -> MemoryReviewStatus {
        match self {
            Self::PotentialConflictConfirmed
            | Self::HistoricalChangeConfirmed
            | Self::PreserveBoth => MemoryReviewStatus::Confirmed,
            Self::Dismissed => MemoryReviewStatus::Dismissed,
            Self::ConfirmedDuplicate | Self::ArchiveRedundantMemory | Self::CreateNewVersion => {
                MemoryReviewStatus::Resolved
            }
        }
    }
}

impl fmt::Display for MemoryReviewDecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MemoryReviewDecision {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "confirmed_duplicate" => Ok(Self::ConfirmedDuplicate),
            "potential_conflict_confirmed" => Ok(Self::PotentialConflictConfirmed),
            "historical_change_confirmed" => Ok(Self::HistoricalChangeConfirmed),
            "preserve_both" => Ok(Self::PreserveBoth),
            "dismissed" => Ok(Self::Dismissed),
            "archive_redundant_memory" => Ok(Self::ArchiveRedundantMemory),
            "create_new_version" => Ok(Self::CreateNewVersion),
            other => Err(DomainError::Validation(format!(
                "unsupported review decision '{other}'"
            ))),
        }
    }
}

/// Actor representation respecting current lack of client authentication in PALLAVI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewActorKind {
    LocalDevReviewer,
    HumanUser,
    AgentSystem,
}

impl ReviewActorKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalDevReviewer => "local_dev_reviewer",
            Self::HumanUser => "human_user",
            Self::AgentSystem => "agent_system",
        }
    }
}

impl FromStr for ReviewActorKind {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "local_dev_reviewer" => Ok(Self::LocalDevReviewer),
            "human_user" => Ok(Self::HumanUser),
            "agent_system" => Ok(Self::AgentSystem),
            other => Err(DomainError::Validation(format!(
                "unsupported review actor kind '{other}'"
            ))),
        }
    }
}

/// Auditable actor context recorded with every review decision.
///
/// Authenticated requests bind to [`ReviewActor::from_authenticated_principal`]. Unauthenticated
/// local development mode (when explicitly disabled on loopback) coerces callers to
/// [`ReviewActorKind::LocalDevReviewer`] with `authenticated = false` rather than trusting
/// arbitrary request-body identities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewActor {
    pub actor_id: String,
    pub actor_kind: ReviewActorKind,
    pub authenticated: bool,
    pub actor_principal_id: Option<PrincipalId>,
}

impl ReviewActor {
    /// Builds an authenticated reviewer identity directly from a verified [`AuthenticatedPrincipal`].
    pub fn from_authenticated_principal(
        principal: &AuthenticatedPrincipal,
    ) -> Result<Self, DomainError> {
        let actor_kind = match principal.principal_type {
            PrincipalType::Human => ReviewActorKind::HumanUser,
            PrincipalType::Agent => ReviewActorKind::AgentSystem,
            PrincipalType::Service => {
                return Err(DomainError::Validation(
                    "service principals cannot act as memory review actors".to_owned(),
                ));
            }
        };
        Ok(Self {
            actor_id: principal.external_key.clone(),
            actor_kind,
            authenticated: true,
            actor_principal_id: Some(principal.principal_id),
        })
    }

    /// Builds an unauthenticated local-development reviewer identity for loopback API requests.
    pub fn local_dev_reviewer(label: Option<&str>) -> Result<Self, DomainError> {
        let cleaned = match label.map(str::trim).filter(|s| !s.is_empty()) {
            Some(custom) => validate_non_empty_text("reviewer_label", custom, MAX_LABEL_CHARS)?,
            None => "local-dev-reviewer".to_owned(),
        };
        Ok(Self {
            actor_id: cleaned,
            actor_kind: ReviewActorKind::LocalDevReviewer,
            authenticated: false,
            actor_principal_id: None,
        })
    }
}

/// Event kind stored in the append-only [`ReviewDecisionEvent`] audit table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewAuditEventKind {
    Created,
    Confirmed,
    Dismissed,
    Resolved,
    Stale,
    Archived,
    VersionCreated,
}

impl ReviewAuditEventKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::Confirmed => "confirmed",
            Self::Dismissed => "dismissed",
            Self::Resolved => "resolved",
            Self::Stale => "stale",
            Self::Archived => "archived",
            Self::VersionCreated => "version_created",
        }
    }
}

impl FromStr for ReviewAuditEventKind {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "created" => Ok(Self::Created),
            "confirmed" => Ok(Self::Confirmed),
            "dismissed" => Ok(Self::Dismissed),
            "resolved" => Ok(Self::Resolved),
            "stale" => Ok(Self::Stale),
            "archived" => Ok(Self::Archived),
            "version_created" => Ok(Self::VersionCreated),
            other => Err(DomainError::Validation(format!(
                "unsupported review audit event kind '{other}'"
            ))),
        }
    }
}

/// Append-only audit log entry capturing each state transition on a [`MemoryReview`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewDecisionEvent {
    pub id: Uuid,
    pub review_id: MemoryReviewId,
    pub event_kind: ReviewAuditEventKind,
    pub previous_status: Option<MemoryReviewStatus>,
    pub new_status: MemoryReviewStatus,
    pub decision: Option<MemoryReviewDecision>,
    pub reason: Option<String>,
    pub actor_id: String,
    pub actor_kind: ReviewActorKind,
    pub target_fingerprint: String,
    pub candidate_fingerprint: String,
    pub metadata: Value,
    pub created_at: DateTime<Utc>,
}

/// Durable relationship category between two memories (distinct from temporal `supersedes_memory_id`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryRelationshipType {
    Duplicate,
}

impl MemoryRelationshipType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Duplicate => "duplicate",
        }
    }
}

impl FromStr for MemoryRelationshipType {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "duplicate" => Ok(Self::Duplicate),
            other => Err(DomainError::Validation(format!(
                "unsupported memory relationship type '{other}'"
            ))),
        }
    }
}

/// Persistent confirmed duplicate relationship stored separately from M05.1 supersession chains.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryRelationship {
    pub id: MemoryRelationshipId,
    pub canonical_memory_id: MemoryId,
    pub duplicate_memory_id: MemoryId,
    pub relationship_type: MemoryRelationshipType,
    pub source_review_id: Option<MemoryReviewId>,
    pub decision: MemoryReviewDecision,
    pub explanation: Option<String>,
    pub actor_id: String,
    pub actor_kind: ReviewActorKind,
    pub confirmed_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

impl MemoryRelationship {
    /// Validates non-self duplicate link constraints prior to persistence.
    pub fn validate_pair(canonical: MemoryId, duplicate: MemoryId) -> Result<(), DomainError> {
        if canonical == duplicate {
            return Err(DomainError::Validation(
                "canonical_memory_id and duplicate_memory_id must be distinct".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Persistent auditable suggestion review connecting M05.2 analysis outputs to explicit resolutions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryReview {
    pub id: MemoryReviewId,
    pub pair_low_memory_id: Option<MemoryId>,
    pub pair_high_memory_id: Option<MemoryId>,
    pub target_memory_id: Option<MemoryId>,
    pub candidate_memory_id: Option<MemoryId>,
    pub target_version: i32,
    pub candidate_version: i32,
    pub target_fingerprint: String,
    pub candidate_fingerprint: String,
    pub classification: MemoryComparisonClassification,
    pub confidence: AnalysisConfidence,
    pub temporal_relationship: TemporalRelationship,
    pub recommended_action: RecommendedReviewAction,
    pub analysis_reason: String,
    pub evidence: Vec<AnalysisEvidence>,
    pub status: MemoryReviewStatus,
    pub decision: Option<MemoryReviewDecision>,
    pub decision_reason: Option<String>,
    pub actor_id: Option<String>,
    pub actor_kind: Option<ReviewActorKind>,
    pub decided_at: Option<DateTime<Utc>>,
    pub resulting_relationship_id: Option<MemoryRelationshipId>,
    pub resulting_version_memory_id: Option<MemoryId>,
    pub archived_memory_id: Option<MemoryId>,
    pub version: i32,
    pub stale_reason: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Computes a deterministic SHA-256 fingerprint over a memory's review-relevant state.
///
/// Any change to `content`, `version`, `lifecycle_status`, `valid_from`, or `valid_until`
/// invalidates stale pending/dismissed reviews so updated facts can be re-evaluated cleanly.
#[must_use]
pub fn compute_memory_fingerprint(memory: &MemoryRecord) -> String {
    let payload = format!(
        "id={}|v={}|status={}|type={}|valid_from={}|valid_until={}|content={}",
        memory.id.as_uuid(),
        memory.version,
        memory.lifecycle_status.as_str(),
        memory.memory_type.as_str(),
        memory
            .valid_from
            .map_or_else(|| "none".to_owned(), |d| d.to_rfc3339()),
        memory
            .valid_until
            .map_or_else(|| "none".to_owned(), |d| d.to_rfc3339()),
        memory.content.as_str(),
    );
    sha256_hex(payload.as_bytes())
}

/// Validates optional human-supplied decision or analysis reason strings cleanly.
pub fn normalize_optional_reason(
    field: &str,
    raw: Option<&str>,
) -> Result<Option<String>, DomainError> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(text) => Ok(Some(validate_non_empty_text(
            field,
            text,
            MAX_MEMORY_CONTENT_CHARS,
        )?)),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use chrono::Duration as ChronoDuration;
    use serde_json::json;

    use super::*;
    use crate::memory::{MemoryType, NewMemoryRecord};

    fn make_mem(content: &str) -> MemoryRecord {
        MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: content.to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.8,
            confidence: 0.9,
            metadata: json!({}),
        })
        .unwrap()
    }

    #[test]
    fn ordered_pair_is_symmetric_and_rejects_self_links() {
        let a = MemoryId::new();
        let b = MemoryId::new();
        assert_eq!(
            OrderedMemoryPair::new(a, b).unwrap(),
            OrderedMemoryPair::new(b, a).unwrap()
        );
        assert!(OrderedMemoryPair::new(a, a).is_err());
        assert!(MemoryRelationship::validate_pair(a, a).is_err());
    }

    #[test]
    fn fingerprint_changes_on_content_lifecycle_or_valid_time_edits() {
        let m1 = make_mem("User lives in Berlin.");
        let fp1 = compute_memory_fingerprint(&m1);

        let mut m_archived = m1.clone();
        m_archived.archive().unwrap();
        assert_ne!(fp1, compute_memory_fingerprint(&m_archived));

        let m_dated = m1
            .with_valid_time(Some(Utc::now() - ChronoDuration::days(10)), None)
            .unwrap();
        assert_ne!(fp1, compute_memory_fingerprint(&m_dated));
    }

    #[test]
    fn local_dev_actor_is_explicitly_unauthenticated() {
        let actor = ReviewActor::local_dev_reviewer(Some("  priya  ")).unwrap();
        assert_eq!(actor.actor_id, "priya");
        assert_eq!(actor.actor_kind, ReviewActorKind::LocalDevReviewer);
        assert!(!actor.authenticated);
    }

    #[test]
    fn review_decisions_map_to_expected_statuses() {
        assert_eq!(
            MemoryReviewDecision::ConfirmedDuplicate.target_status(),
            MemoryReviewStatus::Resolved
        );
        assert_eq!(
            MemoryReviewDecision::PreserveBoth.target_status(),
            MemoryReviewStatus::Confirmed
        );
        assert_eq!(
            MemoryReviewDecision::Dismissed.target_status(),
            MemoryReviewStatus::Dismissed
        );
        assert_eq!(
            MemoryReviewDecision::ArchiveRedundantMemory.target_status(),
            MemoryReviewStatus::Resolved
        );
    }
}
