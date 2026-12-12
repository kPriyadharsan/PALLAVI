use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use uuid::Uuid;

use crate::error::DomainError;
use crate::review::MemoryReviewDecision;
use crate::validation::validate_non_empty_text;

pub const API_TOKEN_PREFIX: &str = "plv_tok_";
pub const MAX_PRINCIPAL_KEY_CHARS: usize = 128;
pub const MAX_PRINCIPAL_NAME_CHARS: usize = 160;
pub const MAX_CREDENTIAL_LABEL_CHARS: usize = 128;
pub const MAX_SECURITY_REASON_CHARS: usize = 512;

macro_rules! define_uuid_id {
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

define_uuid_id!(PrincipalId, "Strongly-typed security principal identifier.");
define_uuid_id!(
    CredentialId,
    "Strongly-typed API token credential identifier."
);
define_uuid_id!(
    ApprovalRequestId,
    "Strongly-typed human approval request identifier."
);
define_uuid_id!(
    SecurityAuditEventId,
    "Strongly-typed security audit event identifier."
);

/// Kind of caller identity resolved by authentication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrincipalType {
    Human,
    Agent,
    Service,
}

impl PrincipalType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::Agent => "agent",
            Self::Service => "service",
        }
    }
}

impl FromStr for PrincipalType {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "human" => Ok(Self::Human),
            "agent" => Ok(Self::Agent),
            "service" => Ok(Self::Service),
            other => Err(DomainError::Validation(format!(
                "unsupported principal_type '{other}'"
            ))),
        }
    }
}

/// Starter role template assigning default baseline capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoleTemplate {
    Owner,
    HumanUser,
    Agent,
    InternalService,
    Custom,
}

impl RoleTemplate {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Owner => "owner",
            Self::HumanUser => "human_user",
            Self::Agent => "agent",
            Self::InternalService => "internal_service",
            Self::Custom => "custom",
        }
    }

    /// Returns the default least-privilege capability set for a role template.
    #[must_use]
    pub fn default_capabilities(self) -> BTreeSet<Capability> {
        match self {
            Self::Owner => Capability::all().iter().copied().collect(),
            Self::HumanUser => [
                Capability::MemoryRead,
                Capability::MemorySearch,
                Capability::MemoryCreate,
                Capability::MemoryVersion,
                Capability::MemoryArchive,
                Capability::MemoryDelete,
                Capability::ReviewRead,
                Capability::ReviewCreate,
                Capability::ReviewDecide,
                Capability::ContextAssemble,
                Capability::IndexingRead,
                Capability::AgentSessionCreate,
                Capability::AgentSessionRead,
                Capability::AgentRunCreate,
                Capability::AgentRunRead,
                Capability::AgentRunCancel,
                Capability::AgentRunResume,
            ]
            .into_iter()
            .collect(),
            Self::Agent => [
                Capability::MemoryRead,
                Capability::MemorySearch,
                Capability::MemoryCreate,
                Capability::MemoryVersion,
                Capability::ReviewRead,
                Capability::ReviewCreate,
                Capability::ContextAssemble,
                Capability::AgentExecute,
            ]
            .into_iter()
            .collect(),
            Self::InternalService => [
                Capability::MemoryRead,
                Capability::IndexingRead,
                Capability::IndexingReindex,
            ]
            .into_iter()
            .collect(),
            Self::Custom => BTreeSet::new(),
        }
    }
}

impl FromStr for RoleTemplate {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "owner" => Ok(Self::Owner),
            "human_user" => Ok(Self::HumanUser),
            "agent" => Ok(Self::Agent),
            "internal_service" => Ok(Self::InternalService),
            "custom" => Ok(Self::Custom),
            other => Err(DomainError::Validation(format!(
                "unsupported role_template '{other}'"
            ))),
        }
    }
}

/// Lifecycle state of a security principal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrincipalStatus {
    Active,
    Suspended,
    Revoked,
}

impl PrincipalStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Suspended => "suspended",
            Self::Revoked => "revoked",
        }
    }
}

impl FromStr for PrincipalStatus {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "active" => Ok(Self::Active),
            "suspended" => Ok(Self::Suspended),
            "revoked" => Ok(Self::Revoked),
            other => Err(DomainError::Validation(format!(
                "unsupported principal status '{other}'"
            ))),
        }
    }
}

/// Lifecycle state of an API token credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CredentialStatus {
    Active,
    Revoked,
    Rotated,
    Expired,
}

impl CredentialStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Revoked => "revoked",
            Self::Rotated => "rotated",
            Self::Expired => "expired",
        }
    }
}

impl FromStr for CredentialStatus {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "active" => Ok(Self::Active),
            "revoked" => Ok(Self::Revoked),
            "rotated" => Ok(Self::Rotated),
            "expired" => Ok(Self::Expired),
            other => Err(DomainError::Validation(format!(
                "unsupported credential status '{other}'"
            ))),
        }
    }
}

/// Fine-grained authorization capability scopes enforced by `PolicyEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Capability {
    #[serde(rename = "memory:read")]
    MemoryRead,
    #[serde(rename = "memory:search")]
    MemorySearch,
    #[serde(rename = "memory:create")]
    MemoryCreate,
    #[serde(rename = "memory:version")]
    MemoryVersion,
    #[serde(rename = "memory:archive")]
    MemoryArchive,
    #[serde(rename = "memory:delete")]
    MemoryDelete,
    #[serde(rename = "review:read")]
    ReviewRead,
    #[serde(rename = "review:create")]
    ReviewCreate,
    #[serde(rename = "review:decide")]
    ReviewDecide,
    #[serde(rename = "context:assemble")]
    ContextAssemble,
    #[serde(rename = "indexing:read")]
    IndexingRead,
    #[serde(rename = "indexing:reindex")]
    IndexingReindex,
    #[serde(rename = "agent:execute")]
    AgentExecute,
    #[serde(rename = "agent:delegate")]
    AgentDelegate,
    #[serde(rename = "agent:session:create")]
    AgentSessionCreate,
    #[serde(rename = "agent:session:read")]
    AgentSessionRead,
    #[serde(rename = "agent:run:create")]
    AgentRunCreate,
    #[serde(rename = "agent:run:read")]
    AgentRunRead,
    #[serde(rename = "agent:run:cancel")]
    AgentRunCancel,
    #[serde(rename = "agent:run:resume")]
    AgentRunResume,
    #[serde(rename = "security:manage")]
    SecurityManage,
    #[serde(rename = "credentials:manage")]
    CredentialsManage,
    #[serde(rename = "approvals:manage")]
    ApprovalsManage,
}

impl Capability {
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::MemoryRead,
            Self::MemorySearch,
            Self::MemoryCreate,
            Self::MemoryVersion,
            Self::MemoryArchive,
            Self::MemoryDelete,
            Self::ReviewRead,
            Self::ReviewCreate,
            Self::ReviewDecide,
            Self::ContextAssemble,
            Self::IndexingRead,
            Self::IndexingReindex,
            Self::AgentExecute,
            Self::AgentDelegate,
            Self::AgentSessionCreate,
            Self::AgentSessionRead,
            Self::AgentRunCreate,
            Self::AgentRunRead,
            Self::AgentRunCancel,
            Self::AgentRunResume,
            Self::SecurityManage,
            Self::CredentialsManage,
            Self::ApprovalsManage,
        ]
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MemoryRead => "memory:read",
            Self::MemorySearch => "memory:search",
            Self::MemoryCreate => "memory:create",
            Self::MemoryVersion => "memory:version",
            Self::MemoryArchive => "memory:archive",
            Self::MemoryDelete => "memory:delete",
            Self::ReviewRead => "review:read",
            Self::ReviewCreate => "review:create",
            Self::ReviewDecide => "review:decide",
            Self::ContextAssemble => "context:assemble",
            Self::IndexingRead => "indexing:read",
            Self::IndexingReindex => "indexing:reindex",
            Self::AgentExecute => "agent:execute",
            Self::AgentDelegate => "agent:delegate",
            Self::AgentSessionCreate => "agent:session:create",
            Self::AgentSessionRead => "agent:session:read",
            Self::AgentRunCreate => "agent:run:create",
            Self::AgentRunRead => "agent:run:read",
            Self::AgentRunCancel => "agent:run:cancel",
            Self::AgentRunResume => "agent:run:resume",
            Self::SecurityManage => "security:manage",
            Self::CredentialsManage => "credentials:manage",
            Self::ApprovalsManage => "approvals:manage",
        }
    }

    /// Returns true if granting or minting a token with this capability is privileged.
    #[must_use]
    pub const fn is_privileged(self) -> bool {
        matches!(
            self,
            Self::SecurityManage
                | Self::CredentialsManage
                | Self::ApprovalsManage
                | Self::MemoryDelete
                | Self::IndexingReindex
        )
    }
}

impl FromStr for Capability {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "memory:read" => Ok(Self::MemoryRead),
            "memory:search" => Ok(Self::MemorySearch),
            "memory:create" => Ok(Self::MemoryCreate),
            "memory:version" => Ok(Self::MemoryVersion),
            "memory:archive" => Ok(Self::MemoryArchive),
            "memory:delete" => Ok(Self::MemoryDelete),
            "review:read" => Ok(Self::ReviewRead),
            "review:create" => Ok(Self::ReviewCreate),
            "review:decide" => Ok(Self::ReviewDecide),
            "context:assemble" => Ok(Self::ContextAssemble),
            "indexing:read" => Ok(Self::IndexingRead),
            "indexing:reindex" => Ok(Self::IndexingReindex),
            "agent:execute" => Ok(Self::AgentExecute),
            "agent:delegate" => Ok(Self::AgentDelegate),
            "agent:session:create" => Ok(Self::AgentSessionCreate),
            "agent:session:read" => Ok(Self::AgentSessionRead),
            "agent:run:create" => Ok(Self::AgentRunCreate),
            "agent:run:read" => Ok(Self::AgentRunRead),
            "agent:run:cancel" => Ok(Self::AgentRunCancel),
            "agent:run:resume" => Ok(Self::AgentRunResume),
            "security:manage" => Ok(Self::SecurityManage),
            "credentials:manage" => Ok(Self::CredentialsManage),
            "approvals:manage" => Ok(Self::ApprovalsManage),
            other => Err(DomainError::Validation(format!(
                "unsupported capability '{other}'"
            ))),
        }
    }
}

/// Persisted security principal record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Principal {
    pub id: PrincipalId,
    pub external_key: String,
    pub display_name: String,
    pub principal_type: PrincipalType,
    pub role_template: RoleTemplate,
    pub status: PrincipalStatus,
    pub owner_principal_id: Option<PrincipalId>,
    pub is_bootstrap_owner: bool,
    pub capabilities: BTreeSet<Capability>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Persisted API token credential metadata (never contains plaintext secret).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiCredential {
    pub id: CredentialId,
    pub principal_id: PrincipalId,
    pub label: String,
    pub token_prefix: String,
    pub assigned_scopes: Option<BTreeSet<Capability>>,
    pub status: CredentialStatus,
    pub expires_at: Option<DateTime<Utc>>,
    pub last_used_at: Option<DateTime<Utc>>,
    pub revoked_at: Option<DateTime<Utc>>,
    pub revoked_reason: Option<String>,
    pub rotated_to_credential_id: Option<CredentialId>,
    pub created_by_principal_id: Option<PrincipalId>,
    pub created_at: DateTime<Utc>,
}

/// Verified caller identity attached to authenticated requests and use cases.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthenticatedPrincipal {
    pub principal_id: PrincipalId,
    pub external_key: String,
    pub display_name: String,
    pub principal_type: PrincipalType,
    pub role_template: RoleTemplate,
    pub credential_id: Option<CredentialId>,
    pub effective_capabilities: BTreeSet<Capability>,
}

impl AuthenticatedPrincipal {
    #[must_use]
    pub fn has_capability(&self, capability: Capability) -> bool {
        self.effective_capabilities.contains(&capability)
    }

    #[must_use]
    pub fn is_human(&self) -> bool {
        self.principal_type == PrincipalType::Human
    }

    #[must_use]
    pub fn is_agent(&self) -> bool {
        self.principal_type == PrincipalType::Agent
    }
}

/// Approval workflow state for protected high-impact actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalStatus {
    Pending,
    Approved,
    Rejected,
    Expired,
    Consumed,
}

impl ApprovalStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Approved => "approved",
            Self::Rejected => "rejected",
            Self::Expired => "expired",
            Self::Consumed => "consumed",
        }
    }
}

impl FromStr for ApprovalStatus {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "pending" => Ok(Self::Pending),
            "approved" => Ok(Self::Approved),
            "rejected" => Ok(Self::Rejected),
            "expired" => Ok(Self::Expired),
            "consumed" => Ok(Self::Consumed),
            other => Err(DomainError::Validation(format!(
                "unsupported approval status '{other}'"
            ))),
        }
    }
}

/// Persistent single-use human approval request bound to exact resources, fingerprints, and payload hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalRequest {
    pub id: ApprovalRequestId,
    pub requesting_principal_id: PrincipalId,
    pub action: String,
    pub resource_kind: String,
    pub resource_ids: Vec<String>,
    pub expected_fingerprints: BTreeMap<String, String>,
    pub payload_sha256: String,
    pub reason: String,
    pub status: ApprovalStatus,
    pub decided_by_principal_id: Option<PrincipalId>,
    pub decision_reason: Option<String>,
    pub decided_at: Option<DateTime<Utc>>,
    pub consumed_at: Option<DateTime<Utc>>,
    pub expires_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

/// Outcome recorded on append-only security audit events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecurityAuditOutcome {
    Success,
    Denied,
    Failed,
    Required,
}

impl SecurityAuditOutcome {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Denied => "denied",
            Self::Failed => "failed",
            Self::Required => "required",
        }
    }
}

impl FromStr for SecurityAuditOutcome {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "success" => Ok(Self::Success),
            "denied" => Ok(Self::Denied),
            "failed" => Ok(Self::Failed),
            "required" => Ok(Self::Required),
            other => Err(DomainError::Validation(format!(
                "unsupported security audit outcome '{other}'"
            ))),
        }
    }
}

/// Append-only audit event stored in `security_audit_events`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityAuditEvent {
    pub id: SecurityAuditEventId,
    pub event_type: String,
    pub outcome: SecurityAuditOutcome,
    pub principal_id: Option<PrincipalId>,
    pub principal_type: Option<PrincipalType>,
    pub credential_id: Option<CredentialId>,
    pub action: Option<String>,
    pub resource_kind: Option<String>,
    pub resource_id: Option<String>,
    pub approval_id: Option<ApprovalRequestId>,
    pub reason: Option<String>,
    pub metadata: serde_json::Value,
    pub created_at: DateTime<Utc>,
}

/// High-level action evaluated by `PolicyEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyAction {
    MemoryRead,
    MemoryList,
    MemorySearch,
    MemoryCreate,
    MemoryIngest,
    MemoryVersion,
    MemoryArchive,
    MemoryDelete,
    ContextAssemble,
    MemoryAnalyze,
    ReviewRead,
    ReviewRescan,
    ReviewResolve(MemoryReviewDecision),
    DuplicateArchive,
    IndexingRead,
    IndexingReindex,
    AgentSessionCreate,
    AgentSessionRead,
    AgentRunCreate,
    AgentRunRead,
    AgentRunCancel,
    AgentRunResume,
    SecurityRead,
    CredentialManage { target_is_privileged: bool },
    PrincipalPermissionsManage,
    ApprovalRead,
    ApprovalCreate,
    ApprovalDecide,
}

impl PolicyAction {
    #[must_use]
    pub const fn action_name(self) -> &'static str {
        match self {
            Self::MemoryRead => "memory.read",
            Self::MemoryList => "memory.list",
            Self::MemorySearch => "memory.search",
            Self::MemoryCreate => "memory.create",
            Self::MemoryIngest => "memory.ingest",
            Self::MemoryVersion => "memory.version",
            Self::MemoryArchive => "memory.archive",
            Self::MemoryDelete => "memory.delete",
            Self::ContextAssemble => "context.assemble",
            Self::MemoryAnalyze => "memory.analyze",
            Self::ReviewRead => "review.read",
            Self::ReviewRescan => "review.rescan",
            Self::ReviewResolve(MemoryReviewDecision::ConfirmedDuplicate) => {
                "review.resolve.confirmed_duplicate"
            }
            Self::ReviewResolve(MemoryReviewDecision::PotentialConflictConfirmed) => {
                "review.resolve.potential_conflict_confirmed"
            }
            Self::ReviewResolve(MemoryReviewDecision::HistoricalChangeConfirmed) => {
                "review.resolve.historical_change_confirmed"
            }
            Self::ReviewResolve(MemoryReviewDecision::PreserveBoth) => {
                "review.resolve.preserve_both"
            }
            Self::ReviewResolve(MemoryReviewDecision::Dismissed) => "review.resolve.dismissed",
            Self::ReviewResolve(MemoryReviewDecision::ArchiveRedundantMemory) => {
                "review.resolve.archive_redundant_memory"
            }
            Self::ReviewResolve(MemoryReviewDecision::CreateNewVersion) => {
                "review.resolve.create_new_version"
            }
            Self::DuplicateArchive => "duplicate.archive",
            Self::IndexingRead => "indexing.read",
            Self::IndexingReindex => "indexing.reindex",
            Self::AgentSessionCreate => "agent.session.create",
            Self::AgentSessionRead => "agent.session.read",
            Self::AgentRunCreate => "agent.run.create",
            Self::AgentRunRead => "agent.run.read",
            Self::AgentRunCancel => "agent.run.cancel",
            Self::AgentRunResume => "agent.run.resume",
            Self::SecurityRead => "security.read",
            Self::CredentialManage { .. } => "credentials.manage",
            Self::PrincipalPermissionsManage => "principals.permissions.manage",
            Self::ApprovalRead => "approvals.read",
            Self::ApprovalCreate => "approvals.create",
            Self::ApprovalDecide => "approvals.decide",
        }
    }

    #[must_use]
    pub const fn required_capability(self) -> Capability {
        match self {
            Self::MemoryRead | Self::MemoryList => Capability::MemoryRead,
            Self::MemorySearch | Self::MemoryAnalyze => Capability::MemorySearch,
            Self::MemoryCreate | Self::MemoryIngest => Capability::MemoryCreate,
            Self::MemoryVersion => Capability::MemoryVersion,
            Self::MemoryArchive | Self::DuplicateArchive => Capability::MemoryArchive,
            Self::MemoryDelete => Capability::MemoryDelete,
            Self::ContextAssemble => Capability::ContextAssemble,
            Self::ReviewRead => Capability::ReviewRead,
            Self::ReviewRescan => Capability::ReviewCreate,
            Self::ReviewResolve(_) => Capability::ReviewDecide,
            Self::IndexingRead => Capability::IndexingRead,
            Self::IndexingReindex => Capability::IndexingReindex,
            Self::AgentSessionCreate => Capability::AgentSessionCreate,
            Self::AgentSessionRead => Capability::AgentSessionRead,
            Self::AgentRunCreate => Capability::AgentRunCreate,
            Self::AgentRunRead => Capability::AgentRunRead,
            Self::AgentRunCancel => Capability::AgentRunCancel,
            Self::AgentRunResume => Capability::AgentRunResume,
            Self::SecurityRead | Self::PrincipalPermissionsManage => Capability::SecurityManage,
            Self::CredentialManage { .. } => Capability::CredentialsManage,
            Self::ApprovalRead | Self::ApprovalCreate | Self::ApprovalDecide => {
                Capability::ApprovalsManage
            }
        }
    }
}

/// Decision returned by `PolicyEngine::evaluate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyDecision {
    Allow,
    Deny {
        required_capability: Capability,
        reason: String,
    },
    RequireApproval {
        required_capability: Capability,
        action_name: &'static str,
        reason: String,
    },
}

/// Default-deny capability and human-approval policy evaluator.
pub struct PolicyEngine;

impl PolicyEngine {
    /// Evaluates whether `principal` may execute `action` directly, requires approval, or is denied.
    #[must_use]
    pub fn evaluate(principal: &AuthenticatedPrincipal, action: PolicyAction) -> PolicyDecision {
        if let Some(denial) = check_principal_type_boundaries(principal, action) {
            return denial;
        }
        let required = action.required_capability();
        let has_cap = match action {
            PolicyAction::ApprovalCreate | PolicyAction::ApprovalRead => {
                principal.has_capability(required)
                    || matches!(
                        principal.principal_type,
                        PrincipalType::Agent | PrincipalType::Human
                    )
            }
            _ => principal.has_capability(required),
        };
        if !has_cap {
            return PolicyDecision::Deny {
                required_capability: required,
                reason: format!("missing required capability '{}'", required.as_str()),
            };
        }
        evaluate_approval_requirement(principal, action, required)
    }
}

fn check_principal_type_boundaries(
    principal: &AuthenticatedPrincipal,
    action: PolicyAction,
) -> Option<PolicyDecision> {
    let required = action.required_capability();
    if principal.principal_type != PrincipalType::Human
        && matches!(
            action,
            PolicyAction::ApprovalDecide
                | PolicyAction::PrincipalPermissionsManage
                | PolicyAction::CredentialManage { .. }
                | PolicyAction::SecurityRead
        )
    {
        return Some(PolicyDecision::Deny {
            required_capability: required,
            reason: format!(
                "{} principals are forbidden from '{}'",
                principal.principal_type.as_str(),
                action.action_name()
            ),
        });
    }
    if principal.principal_type == PrincipalType::Service
        && matches!(
            action,
            PolicyAction::MemoryDelete
                | PolicyAction::MemoryArchive
                | PolicyAction::MemoryVersion
                | PolicyAction::DuplicateArchive
                | PolicyAction::ReviewResolve(_)
                | PolicyAction::ReviewRescan
                | PolicyAction::AgentSessionCreate
                | PolicyAction::AgentRunCreate
                | PolicyAction::AgentRunCancel
                | PolicyAction::AgentRunResume
        )
    {
        return Some(PolicyDecision::Deny {
            required_capability: required,
            reason: format!(
                "service principals cannot execute '{}'",
                action.action_name()
            ),
        });
    }
    None
}

fn evaluate_approval_requirement(
    principal: &AuthenticatedPrincipal,
    action: PolicyAction,
    required: Capability,
) -> PolicyDecision {
    match action {
        PolicyAction::MemoryDelete => PolicyDecision::RequireApproval {
            required_capability: required,
            action_name: action.action_name(),
            reason: "permanent memory deletion requires explicit human approval".to_owned(),
        },
        PolicyAction::MemoryArchive | PolicyAction::DuplicateArchive => {
            PolicyDecision::RequireApproval {
                required_capability: required,
                action_name: action.action_name(),
                reason: "archiving authoritative memories requires explicit human approval"
                    .to_owned(),
            }
        }
        PolicyAction::MemoryVersion if principal.is_agent() => PolicyDecision::RequireApproval {
            required_capability: required,
            action_name: action.action_name(),
            reason: "agent-initiated modification of an active memory requires human approval"
                .to_owned(),
        },
        PolicyAction::ReviewResolve(MemoryReviewDecision::ArchiveRedundantMemory) => {
            PolicyDecision::RequireApproval {
                required_capability: required,
                action_name: action.action_name(),
                reason: "archiving redundant memories through review requires human approval"
                    .to_owned(),
            }
        }
        PolicyAction::ReviewResolve(
            MemoryReviewDecision::CreateNewVersion
            | MemoryReviewDecision::ConfirmedDuplicate
            | MemoryReviewDecision::PotentialConflictConfirmed
            | MemoryReviewDecision::HistoricalChangeConfirmed,
        ) if principal.is_agent() => PolicyDecision::RequireApproval {
            required_capability: required,
            action_name: action.action_name(),
            reason: "agent-initiated destructive or state-changing review resolution requires human approval"
                .to_owned(),
        },
        PolicyAction::PrincipalPermissionsManage => PolicyDecision::RequireApproval {
            required_capability: required,
            action_name: action.action_name(),
            reason: "modifying principal capabilities requires explicit human approval".to_owned(),
        },
        PolicyAction::CredentialManage {
            target_is_privileged: true,
        } => PolicyDecision::RequireApproval {
            required_capability: required,
            action_name: action.action_name(),
            reason: "creating, rotating, or revoking privileged credentials requires explicit human approval"
                .to_owned(),
        },
        _ => PolicyDecision::Allow,
    }
}

/// Generated API token material whose plaintext secret is redacted in `Debug` output.
#[derive(Clone)]
pub struct GeneratedToken {
    plaintext: String,
    pub token_prefix: String,
    pub token_hash: String,
}

impl GeneratedToken {
    /// Returns the raw plaintext token strictly for one-time caller display.
    #[must_use]
    pub fn expose_once(&self) -> &str {
        &self.plaintext
    }
}

impl fmt::Debug for GeneratedToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeneratedToken")
            .field("plaintext", &"[REDACTED]")
            .field("token_prefix", &self.token_prefix)
            .field("token_hash", &self.token_hash)
            .finish()
    }
}

/// Generates a 256-bit OS-CSPRNG opaque API token and its SHA-256 hash.
///
/// SHA-256 is appropriate here because tokens have 256 bits of uniform random entropy,
/// eliminating offline brute-force and rainbow-table attacks without slow KDF overhead per request.
pub fn generate_api_token() -> Result<GeneratedToken, DomainError> {
    let mut entropy = [0u8; 32];
    getrandom::fill(&mut entropy)
        .map_err(|err| DomainError::Conflict(format!("OS random generator unavailable: {err}")))?;
    let hex_secret = hex::encode(entropy);
    let plaintext = format!("{API_TOKEN_PREFIX}{hex_secret}");
    let token_prefix = plaintext[..16].to_owned();
    let token_hash = hash_api_token(&plaintext);
    Ok(GeneratedToken {
        plaintext,
        token_prefix,
        token_hash,
    })
}

/// Computes lowercase hex SHA-256 hash of a raw API token.
#[must_use]
pub fn hash_api_token(raw_token: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw_token.trim().as_bytes());
    hex::encode(hasher.finalize())
}

/// Verifies `raw_token` against an expected SHA-256 hex hash in constant time.
#[must_use]
pub fn verify_api_token_hash(raw_token: &str, expected_hash_hex: &str) -> bool {
    let mut expected_bytes = [0u8; 32];
    if hex::decode_to_slice(expected_hash_hex.trim(), &mut expected_bytes).is_err() {
        return false;
    }
    let mut hasher = Sha256::new();
    hasher.update(raw_token.trim().as_bytes());
    let actual = hasher.finalize();
    bool::from(actual.as_slice().ct_eq(&expected_bytes))
}

/// Computes canonical SHA-256 hex digest of a JSON value for approval payload binding.
pub fn sha256_canonical_json(value: &serde_json::Value) -> Result<String, DomainError> {
    let canonical = canonicalize_json_value(value);
    let bytes = serde_json::to_vec(&canonical).map_err(|err| {
        DomainError::Validation(format!("failed to serialize canonical payload: {err}"))
    })?;
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    Ok(hex::encode(hasher.finalize()))
}

fn canonicalize_json_value(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut sorted = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_json_value(v));
            }
            let out: serde_json::Map<String, serde_json::Value> = sorted.into_iter().collect();
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(canonicalize_json_value).collect())
        }
        other => other.clone(),
    }
}

/// Computes effective capabilities by intersecting principal capabilities with optional token attenuation.
#[must_use]
pub fn intersect_capabilities(
    principal_caps: &BTreeSet<Capability>,
    credential_scopes: Option<&BTreeSet<Capability>>,
) -> BTreeSet<Capability> {
    match credential_scopes {
        Some(scopes) => principal_caps.intersection(scopes).copied().collect(),
        None => principal_caps.clone(),
    }
}

/// Validates a non-empty principal external key (lowercase ASCII slug).
pub fn validate_external_key(raw: &str) -> Result<String, DomainError> {
    let trimmed = validate_non_empty_text("external_key", raw, MAX_PRINCIPAL_KEY_CHARS)?;
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '_' | '.'))
    {
        return Err(DomainError::Validation(
            "external_key must contain only lowercase ASCII letters, digits, '-', '_', or '.'"
                .to_owned(),
        ));
    }
    Ok(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_principal(principal_type: PrincipalType, role: RoleTemplate) -> AuthenticatedPrincipal {
        AuthenticatedPrincipal {
            principal_id: PrincipalId::new(),
            external_key: format!("{}-test", role.as_str()),
            display_name: "Test Principal".to_owned(),
            principal_type,
            role_template: role,
            credential_id: Some(CredentialId::new()),
            effective_capabilities: role.default_capabilities(),
        }
    }

    #[test]
    fn generated_tokens_have_high_entropy_and_redacted_debug() {
        let t1 = generate_api_token().unwrap();
        let t2 = generate_api_token().unwrap();
        assert_ne!(t1.expose_once(), t2.expose_once());
        assert!(t1.expose_once().starts_with(API_TOKEN_PREFIX));
        assert_eq!(t1.token_hash.len(), 64);
        assert!(verify_api_token_hash(t1.expose_once(), &t1.token_hash));
        assert!(!verify_api_token_hash(t2.expose_once(), &t1.token_hash));
        let debug = format!("{t1:?}");
        assert!(!debug.contains(t1.expose_once()));
        assert!(debug.contains("[REDACTED]"));
    }

    #[test]
    fn agent_never_inherits_owner_delete_or_security_capabilities() {
        let agent = test_principal(PrincipalType::Agent, RoleTemplate::Agent);
        assert!(matches!(
            PolicyEngine::evaluate(&agent, PolicyAction::MemoryDelete),
            PolicyDecision::Deny { .. }
        ));
        assert!(matches!(
            PolicyEngine::evaluate(&agent, PolicyAction::ApprovalDecide),
            PolicyDecision::Deny { .. }
        ));
        assert!(matches!(
            PolicyEngine::evaluate(&agent, PolicyAction::PrincipalPermissionsManage),
            PolicyDecision::Deny { .. }
        ));
        assert!(matches!(
            PolicyEngine::evaluate(&agent, PolicyAction::MemoryVersion),
            PolicyDecision::RequireApproval { .. }
        ));
        assert_eq!(
            PolicyEngine::evaluate(&agent, PolicyAction::MemorySearch),
            PolicyDecision::Allow
        );
    }

    #[test]
    fn owner_still_requires_approval_for_destructive_operations() {
        let owner = test_principal(PrincipalType::Human, RoleTemplate::Owner);
        assert!(matches!(
            PolicyEngine::evaluate(&owner, PolicyAction::MemoryDelete),
            PolicyDecision::RequireApproval { .. }
        ));
        assert!(matches!(
            PolicyEngine::evaluate(&owner, PolicyAction::MemoryArchive),
            PolicyDecision::RequireApproval { .. }
        ));
        assert!(matches!(
            PolicyEngine::evaluate(&owner, PolicyAction::DuplicateArchive),
            PolicyDecision::RequireApproval { .. }
        ));
        assert_eq!(
            PolicyEngine::evaluate(&owner, PolicyAction::MemoryVersion),
            PolicyDecision::Allow
        );
    }

    #[test]
    fn canonical_json_hash_is_key_order_independent() {
        let a = serde_json::json!({"b": 2, "a": {"d": 4, "c": 3}});
        let b = serde_json::json!({"a": {"c": 3, "d": 4}, "b": 2});
        assert_eq!(
            sha256_canonical_json(&a).unwrap(),
            sha256_canonical_json(&b).unwrap()
        );
    }
}
