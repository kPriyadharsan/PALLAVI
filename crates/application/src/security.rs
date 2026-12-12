use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use pallavi_domain::{
    ApiCredential, ApprovalRequest, ApprovalRequestId, ApprovalStatus, AuthenticatedPrincipal,
    Capability, CredentialId, CredentialStatus, DomainError, GeneratedToken, MemoryId,
    MemoryRelationshipId, MemoryReviewDecision, MemoryReviewId, MemorySource, NewVersionInput,
    OutboxEvent, OutboxEventId, PolicyAction, PolicyDecision, PolicyEngine, Principal, PrincipalId,
    PrincipalStatus, PrincipalType, ReviewActor, RoleTemplate, SecurityAuditEvent,
    SecurityAuditEventId, SecurityAuditOutcome, generate_api_token, hash_api_token,
    intersect_capabilities, sha256_canonical_json, validate_external_key, verify_api_token_hash,
};
use serde_json::{Value, json};

use crate::error::ApplicationError;
use crate::ports::{DeferredVersionIdempotency, MemoryArchiveTransition, MemoryVersionTransition};
use crate::reviews::{
    ArchiveDuplicateRelationshipCommand, ArchiveDuplicateRelationshipOutcome,
    DeferredArchiveDuplicateIdempotency, DeferredReviewIdempotency, PreparedReviewVersionInput,
    ResolveMemoryReviewCommand, ResolveMemoryReviewOutcome,
};

/// Result of looking up an API token hash in persistent storage.
#[derive(Debug, Clone)]
pub enum TokenLookupResult {
    Active {
        principal: Box<Principal>,
        credential: Box<ApiCredential>,
        token_hash: String,
    },
    Inactive {
        principal_id: PrincipalId,
        credential_id: CredentialId,
        reason: String,
    },
    NotFound,
}

/// Command to bootstrap the initial local Owner principal and its first credential.
#[derive(Debug, Clone)]
pub struct BootstrapOwnerCommand {
    pub external_key: String,
    pub display_name: String,
    pub credential_label: String,
    pub credential_expires_at: Option<DateTime<Utc>>,
}

/// Result of running the one-time Owner bootstrap operation.
#[derive(Debug, Clone)]
pub enum BootstrapOwnerOutcome {
    Created {
        principal: Box<Principal>,
        credential: Box<ApiCredential>,
        token: GeneratedToken,
    },
    AlreadyBootstrapped {
        principal_id: PrincipalId,
        external_key: String,
    },
}

/// Input to create a new human, agent, or service principal.
#[derive(Debug, Clone)]
pub struct CreatePrincipalCommand {
    pub external_key: String,
    pub display_name: String,
    pub principal_type: PrincipalType,
    pub role_template: RoleTemplate,
    pub owner_principal_id: Option<PrincipalId>,
    pub explicit_capabilities: Option<BTreeSet<Capability>>,
}

/// Input to mint an API token credential for an existing principal.
#[derive(Debug, Clone)]
pub struct CreateCredentialCommand {
    pub principal_id: PrincipalId,
    pub label: String,
    pub assigned_scopes: Option<BTreeSet<Capability>>,
    pub expires_at: Option<DateTime<Utc>>,
    pub created_by_principal_id: Option<PrincipalId>,
}

/// Input to rotate an existing active API credential into a fresh token.
#[derive(Debug, Clone)]
pub struct RotateCredentialCommand {
    pub credential_id: CredentialId,
    pub new_label: Option<String>,
    pub new_expires_at: Option<DateTime<Utc>>,
    pub actor_principal_id: PrincipalId,
}

/// Input to revoke an existing API credential.
#[derive(Debug, Clone)]
pub struct RevokeCredentialCommand {
    pub credential_id: CredentialId,
    pub reason: String,
    pub actor_principal_id: PrincipalId,
}

/// Input to replace a principal's explicit capability set.
#[derive(Debug, Clone)]
pub struct UpdatePrincipalCapabilitiesCommand {
    pub principal_id: PrincipalId,
    pub capabilities: BTreeSet<Capability>,
    pub granted_by_principal_id: PrincipalId,
}

/// Input to create a single-use human approval request bound to target resources and payload.
#[derive(Debug, Clone)]
pub struct CreateApprovalRequestCommand {
    pub action: String,
    pub resource_kind: String,
    pub resource_ids: Vec<String>,
    pub expected_fingerprints: BTreeMap<String, String>,
    pub payload: Value,
    pub reason: String,
    pub ttl: Option<Duration>,
}

/// Binding specification verified atomically inside the database transaction consuming an approval.
#[derive(Debug, Clone)]
pub struct ApprovalConsumptionSpec {
    pub approval_id: ApprovalRequestId,
    pub requesting_principal_id: PrincipalId,
    pub expected_action: String,
    pub expected_resource_kind: String,
    pub expected_resource_ids: Vec<String>,
    pub expected_payload_sha256: String,
}

/// Append-only audit record input persisted to `security_audit_events`.
#[derive(Debug, Clone)]
pub struct NewSecurityAuditEvent {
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
    pub metadata: Value,
}

/// Repository port managing principals, hashed credentials, approvals, and security audit logs.
#[async_trait]
pub trait SecurityRepository: Send + Sync {
    async fn lookup_token_for_auth(
        &self,
        token_hash: &str,
        now: DateTime<Utc>,
    ) -> Result<TokenLookupResult, ApplicationError>;

    async fn touch_credential_last_used(
        &self,
        credential_id: CredentialId,
        used_at: DateTime<Utc>,
    ) -> Result<(), ApplicationError>;

    async fn bootstrap_owner(
        &self,
        cmd: BootstrapOwnerCommand,
        token: GeneratedToken,
    ) -> Result<BootstrapOwnerOutcome, ApplicationError>;

    async fn create_principal(
        &self,
        cmd: CreatePrincipalCommand,
        capabilities: &BTreeSet<Capability>,
        audit_actor: PrincipalId,
    ) -> Result<Principal, ApplicationError>;

    async fn get_principal(&self, id: PrincipalId) -> Result<Option<Principal>, ApplicationError>;

    async fn list_principals(&self) -> Result<Vec<Principal>, ApplicationError>;

    async fn update_principal_capabilities(
        &self,
        cmd: UpdatePrincipalCapabilitiesCommand,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<Principal, ApplicationError>;

    async fn create_credential(
        &self,
        cmd: CreateCredentialCommand,
        token: GeneratedToken,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<(ApiCredential, GeneratedToken), ApplicationError>;

    async fn rotate_credential(
        &self,
        cmd: RotateCredentialCommand,
        token: GeneratedToken,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<(ApiCredential, GeneratedToken), ApplicationError>;

    async fn revoke_credential(
        &self,
        cmd: RevokeCredentialCommand,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<ApiCredential, ApplicationError>;

    async fn list_credentials(
        &self,
        principal_id: PrincipalId,
    ) -> Result<Vec<ApiCredential>, ApplicationError>;

    async fn get_credential(
        &self,
        credential_id: CredentialId,
    ) -> Result<Option<ApiCredential>, ApplicationError>;

    async fn create_approval_request(
        &self,
        requesting_principal_id: PrincipalId,
        requesting_principal_type: PrincipalType,
        cmd: &CreateApprovalRequestCommand,
        payload_sha256: &str,
        expires_at: DateTime<Utc>,
    ) -> Result<ApprovalRequest, ApplicationError>;

    async fn decide_approval_request(
        &self,
        approval_id: ApprovalRequestId,
        decider: &AuthenticatedPrincipal,
        approve: bool,
        decision_reason: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<ApprovalRequest, ApplicationError>;

    async fn get_approval_request(
        &self,
        id: ApprovalRequestId,
    ) -> Result<Option<ApprovalRequest>, ApplicationError>;

    async fn list_approval_requests(
        &self,
        status: Option<ApprovalStatus>,
        limit: u32,
    ) -> Result<Vec<ApprovalRequest>, ApplicationError>;

    async fn append_audit_event(
        &self,
        event: NewSecurityAuditEvent,
    ) -> Result<(), ApplicationError>;

    async fn list_audit_events(
        &self,
        limit: u32,
    ) -> Result<Vec<SecurityAuditEvent>, ApplicationError>;
}

/// Transactional port executing approval-protected memory & review mutations inside a single DB transaction.
#[async_trait]
pub trait ProtectedMemoryExecutor: Send + Sync {
    async fn delete_memory_with_approval(
        &self,
        memory_id: MemoryId,
        event: &OutboxEvent,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<bool, ApplicationError>;

    async fn archive_memory_with_approval(
        &self,
        memory_id: MemoryId,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<Option<MemoryArchiveTransition>, ApplicationError>;

    async fn create_memory_version_with_approval(
        &self,
        target_memory_id: MemoryId,
        new_source: Option<&MemorySource>,
        version_input: &NewVersionInput,
        idempotency: Option<DeferredVersionIdempotency>,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<MemoryVersionTransition, ApplicationError>;

    async fn resolve_review_with_approval(
        &self,
        cmd: ResolveMemoryReviewCommand,
        prepared_version: Option<PreparedReviewVersionInput>,
        idempotency: Option<DeferredReviewIdempotency>,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<ResolveMemoryReviewOutcome, ApplicationError>;

    async fn archive_duplicate_with_approval(
        &self,
        cmd: ArchiveDuplicateRelationshipCommand,
        idempotency: Option<DeferredArchiveDuplicateIdempotency>,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<ArchiveDuplicateRelationshipOutcome, ApplicationError>;
}

/// Input payload for executing an approval-gated memory version creation.
pub struct ProtectedVersionCommand<'a> {
    pub target_memory_id: MemoryId,
    pub new_source: Option<&'a MemorySource>,
    pub version_input: &'a NewVersionInput,
    pub idempotency: Option<DeferredVersionIdempotency>,
    pub approval_id: ApprovalRequestId,
    pub payload_for_hash: &'a Value,
}

/// Application use-case coordinating authentication, authorization, approvals, and security auditing.
pub struct SecurityGovernanceUseCase {
    repo: Arc<dyn SecurityRepository>,
    protected_executor: Option<Arc<dyn ProtectedMemoryExecutor>>,
    default_token_ttl: Option<Duration>,
    default_approval_ttl: Duration,
}

impl SecurityGovernanceUseCase {
    pub fn new(
        repo: Arc<dyn SecurityRepository>,
        protected_executor: Option<Arc<dyn ProtectedMemoryExecutor>>,
        default_token_ttl: Option<Duration>,
        default_approval_ttl: Duration,
    ) -> Self {
        Self {
            repo,
            protected_executor,
            default_token_ttl,
            default_approval_ttl,
        }
    }

    /// Authenticates an opaque API bearer token, validating status, expiry, and constant-time hash match.
    pub async fn authenticate_token(
        &self,
        raw_token: &str,
    ) -> Result<AuthenticatedPrincipal, ApplicationError> {
        let trimmed = raw_token.trim();
        if trimmed.is_empty() {
            return Err(ApplicationError::Unauthorized(
                "missing API bearer token".to_owned(),
            ));
        }
        let presented_hash = hash_api_token(trimmed);
        let now = Utc::now();

        match self
            .repo
            .lookup_token_for_auth(&presented_hash, now)
            .await?
        {
            TokenLookupResult::Active {
                principal,
                credential,
                token_hash,
            } => {
                self.verify_active_token_lookup(trimmed, *principal, *credential, &token_hash, now)
                    .await
            }
            TokenLookupResult::Inactive {
                principal_id,
                credential_id,
                reason,
            } => {
                self.record_auth_failure(Some(principal_id), None, Some(credential_id), &reason)
                    .await;
                Err(ApplicationError::Unauthorized(reason))
            }
            TokenLookupResult::NotFound => {
                self.record_auth_failure(None, None, None, "unknown API token")
                    .await;
                Err(ApplicationError::Unauthorized(
                    "invalid API token".to_owned(),
                ))
            }
        }
    }

    async fn verify_active_token_lookup(
        &self,
        raw_token: &str,
        principal: Principal,
        credential: ApiCredential,
        token_hash: &str,
        now: DateTime<Utc>,
    ) -> Result<AuthenticatedPrincipal, ApplicationError> {
        if !verify_api_token_hash(raw_token, token_hash) {
            self.record_auth_failure(None, None, None, "token hash verification mismatch")
                .await;
            return Err(ApplicationError::Unauthorized(
                "invalid API token".to_owned(),
            ));
        }
        if principal.status != PrincipalStatus::Active {
            self.record_auth_failure(
                Some(principal.id),
                Some(principal.principal_type),
                Some(credential.id),
                "principal is inactive",
            )
            .await;
            return Err(ApplicationError::Unauthorized(
                "principal is not active".to_owned(),
            ));
        }
        if credential.status != CredentialStatus::Active
            || credential.expires_at.is_some_and(|exp| exp <= now)
        {
            self.record_auth_failure(
                Some(principal.id),
                Some(principal.principal_type),
                Some(credential.id),
                "credential expired or inactive",
            )
            .await;
            return Err(ApplicationError::Unauthorized(
                "credential is expired or revoked".to_owned(),
            ));
        }

        let effective_capabilities =
            intersect_capabilities(&principal.capabilities, credential.assigned_scopes.as_ref());
        let _ = self
            .repo
            .touch_credential_last_used(credential.id, now)
            .await;
        let _ = self
            .repo
            .append_audit_event(NewSecurityAuditEvent {
                event_type: "auth.token".to_owned(),
                outcome: SecurityAuditOutcome::Success,
                principal_id: Some(principal.id),
                principal_type: Some(principal.principal_type),
                credential_id: Some(credential.id),
                action: Some("auth.authenticate".to_owned()),
                resource_kind: Some("credential".to_owned()),
                resource_id: Some(credential.id.to_string()),
                approval_id: None,
                reason: None,
                metadata: json!({"token_prefix": credential.token_prefix}),
            })
            .await;

        Ok(AuthenticatedPrincipal {
            principal_id: principal.id,
            external_key: principal.external_key,
            display_name: principal.display_name,
            principal_type: principal.principal_type,
            role_template: principal.role_template,
            credential_id: Some(credential.id),
            effective_capabilities,
        })
    }

    /// Evaluates `PolicyEngine` for `action`; enforces capabilities and records denial/approval-required audits.
    pub async fn authorize_action(
        &self,
        principal: &AuthenticatedPrincipal,
        action: PolicyAction,
        approval_id: Option<ApprovalRequestId>,
        resource_kind: &str,
        resource_id: Option<&str>,
    ) -> Result<(), ApplicationError> {
        match PolicyEngine::evaluate(principal, action) {
            PolicyDecision::Allow => Ok(()),
            PolicyDecision::Deny {
                required_capability,
                reason,
            } => {
                let _ = self
                    .repo
                    .append_audit_event(NewSecurityAuditEvent {
                        event_type: "authz.decision".to_owned(),
                        outcome: SecurityAuditOutcome::Denied,
                        principal_id: Some(principal.principal_id),
                        principal_type: Some(principal.principal_type),
                        credential_id: principal.credential_id,
                        action: Some(action.action_name().to_owned()),
                        resource_kind: Some(resource_kind.to_owned()),
                        resource_id: resource_id.map(ToOwned::to_owned),
                        approval_id: None,
                        reason: Some(reason.clone()),
                        metadata: json!({"required_capability": required_capability.as_str()}),
                    })
                    .await;
                Err(ApplicationError::Forbidden(reason))
            }
            PolicyDecision::RequireApproval {
                action_name,
                reason,
                ..
            } => {
                if approval_id.is_some() {
                    Ok(())
                } else {
                    let _ = self
                        .repo
                        .append_audit_event(NewSecurityAuditEvent {
                            event_type: "approval.required".to_owned(),
                            outcome: SecurityAuditOutcome::Required,
                            principal_id: Some(principal.principal_id),
                            principal_type: Some(principal.principal_type),
                            credential_id: principal.credential_id,
                            action: Some(action_name.to_owned()),
                            resource_kind: Some(resource_kind.to_owned()),
                            resource_id: resource_id.map(ToOwned::to_owned),
                            approval_id: None,
                            reason: Some(reason.clone()),
                            metadata: json!({}),
                        })
                        .await;
                    Err(ApplicationError::ApprovalRequired {
                        action: action_name.to_owned(),
                        reason,
                    })
                }
            }
        }
    }

    pub async fn bootstrap_owner(
        &self,
        external_key: &str,
        display_name: &str,
        credential_label: &str,
    ) -> Result<BootstrapOwnerOutcome, ApplicationError> {
        let cleaned_key = validate_external_key(external_key)?;
        if display_name.trim().is_empty() || credential_label.trim().is_empty() {
            return Err(ApplicationError::Domain(DomainError::Validation(
                "display_name and credential_label cannot be blank".to_owned(),
            )));
        }
        let token = generate_api_token()?;
        let expires_at = self
            .default_token_ttl
            .and_then(|d| chrono::Duration::from_std(d).ok())
            .map(|d| Utc::now() + d);
        self.repo
            .bootstrap_owner(
                BootstrapOwnerCommand {
                    external_key: cleaned_key,
                    display_name: display_name.trim().to_owned(),
                    credential_label: credential_label.trim().to_owned(),
                    credential_expires_at: expires_at,
                },
                token,
            )
            .await
    }

    pub async fn create_principal(
        &self,
        caller: &AuthenticatedPrincipal,
        cmd: CreatePrincipalCommand,
    ) -> Result<Principal, ApplicationError> {
        self.authorize_action(caller, PolicyAction::SecurityRead, None, "principal", None)
            .await?;
        let cleaned_key = validate_external_key(&cmd.external_key)?;
        if cmd.display_name.trim().is_empty() {
            return Err(ApplicationError::Domain(DomainError::Validation(
                "display_name cannot be empty".to_owned(),
            )));
        }
        if cmd.principal_type != PrincipalType::Human && cmd.role_template == RoleTemplate::Owner {
            return Err(ApplicationError::Forbidden(
                "non-human principals cannot be assigned the 'owner' role template".to_owned(),
            ));
        }
        let mut caps = cmd
            .explicit_capabilities
            .clone()
            .unwrap_or_else(|| cmd.role_template.default_capabilities());
        if cmd.principal_type == PrincipalType::Agent {
            // Agents cannot receive governance capabilities directly on creation.
            caps.retain(|c| {
                !matches!(
                    c,
                    Capability::SecurityManage
                        | Capability::CredentialsManage
                        | Capability::ApprovalsManage
                )
            });
        }
        let normalized = CreatePrincipalCommand {
            external_key: cleaned_key,
            display_name: cmd.display_name.trim().to_owned(),
            ..cmd
        };
        self.repo
            .create_principal(normalized, &caps, caller.principal_id)
            .await
    }

    pub async fn update_principal_capabilities(
        &self,
        caller: &AuthenticatedPrincipal,
        principal_id: PrincipalId,
        capabilities: BTreeSet<Capability>,
        approval_id: Option<ApprovalRequestId>,
    ) -> Result<Principal, ApplicationError> {
        let target_key = principal_id.to_string();
        self.authorize_action(
            caller,
            PolicyAction::PrincipalPermissionsManage,
            approval_id,
            "principal",
            Some(&target_key),
        )
        .await?;
        let approval_id = approval_id.ok_or_else(|| ApplicationError::ApprovalRequired {
            action: PolicyAction::PrincipalPermissionsManage
                .action_name()
                .to_owned(),
            reason: "modifying principal capabilities requires explicit human approval".to_owned(),
        })?;

        let cap_names: Vec<&str> = capabilities.iter().map(|c| c.as_str()).collect();
        let payload_sha256 = sha256_canonical_json(&json!({
            "principal_id": target_key,
            "capabilities": cap_names,
        }))?;
        let spec = ApprovalConsumptionSpec {
            approval_id,
            requesting_principal_id: caller.principal_id,
            expected_action: PolicyAction::PrincipalPermissionsManage
                .action_name()
                .to_owned(),
            expected_resource_kind: "principal".to_owned(),
            expected_resource_ids: vec![target_key],
            expected_payload_sha256: payload_sha256,
        };
        self.repo
            .update_principal_capabilities(
                UpdatePrincipalCapabilitiesCommand {
                    principal_id,
                    capabilities,
                    granted_by_principal_id: caller.principal_id,
                },
                Some(&spec),
            )
            .await
    }

    pub async fn create_credential(
        &self,
        caller: &AuthenticatedPrincipal,
        principal_id: PrincipalId,
        label: String,
        assigned_scopes: Option<BTreeSet<Capability>>,
        expires_at: Option<DateTime<Utc>>,
        approval_id: Option<ApprovalRequestId>,
    ) -> Result<(ApiCredential, GeneratedToken), ApplicationError> {
        let target = self
            .repo
            .get_principal(principal_id)
            .await?
            .ok_or_else(|| {
                ApplicationError::Domain(DomainError::NotFound {
                    entity: "principal",
                    id: principal_id.to_string(),
                })
            })?;
        let effective_scopes =
            intersect_capabilities(&target.capabilities, assigned_scopes.as_ref());
        let target_is_privileged = effective_scopes.iter().any(|c| c.is_privileged())
            || target.role_template == RoleTemplate::Owner;

        let action = PolicyAction::CredentialManage {
            target_is_privileged,
        };
        let target_id_str = principal_id.to_string();
        self.authorize_action(
            caller,
            action,
            approval_id,
            "principal",
            Some(&target_id_str),
        )
        .await?;

        let spec = if target_is_privileged {
            let aid = approval_id.ok_or_else(|| ApplicationError::ApprovalRequired {
                action: action.action_name().to_owned(),
                reason: "minting privileged credentials requires human approval".to_owned(),
            })?;
            let scope_list: Option<Vec<&str>> = assigned_scopes
                .as_ref()
                .map(|s| s.iter().map(|c| c.as_str()).collect());
            let payload_sha256 = sha256_canonical_json(&json!({
                "principal_id": target_id_str,
                "label": label.trim(),
                "assigned_scopes": scope_list,
            }))?;
            Some(ApprovalConsumptionSpec {
                approval_id: aid,
                requesting_principal_id: caller.principal_id,
                expected_action: action.action_name().to_owned(),
                expected_resource_kind: "principal".to_owned(),
                expected_resource_ids: vec![target_id_str],
                expected_payload_sha256: payload_sha256,
            })
        } else {
            None
        };

        let token = generate_api_token()?;
        let computed_expiry = expires_at.or_else(|| {
            self.default_token_ttl
                .and_then(|d| chrono::Duration::from_std(d).ok())
                .map(|d| Utc::now() + d)
        });
        self.repo
            .create_credential(
                CreateCredentialCommand {
                    principal_id,
                    label: label.trim().to_owned(),
                    assigned_scopes,
                    expires_at: computed_expiry,
                    created_by_principal_id: Some(caller.principal_id),
                },
                token,
                spec.as_ref(),
            )
            .await
    }

    pub async fn rotate_credential(
        &self,
        caller: &AuthenticatedPrincipal,
        credential_id: CredentialId,
        new_label: Option<String>,
        new_expires_at: Option<DateTime<Utc>>,
        approval_id: Option<ApprovalRequestId>,
    ) -> Result<(ApiCredential, GeneratedToken), ApplicationError> {
        let existing = self
            .repo
            .get_credential(credential_id)
            .await?
            .ok_or_else(|| {
                ApplicationError::Domain(DomainError::NotFound {
                    entity: "credential",
                    id: credential_id.to_string(),
                })
            })?;
        let principal = self
            .repo
            .get_principal(existing.principal_id)
            .await?
            .ok_or_else(|| {
                ApplicationError::Domain(DomainError::NotFound {
                    entity: "principal",
                    id: existing.principal_id.to_string(),
                })
            })?;
        let effective =
            intersect_capabilities(&principal.capabilities, existing.assigned_scopes.as_ref());
        let target_is_privileged = effective.iter().any(|c| c.is_privileged())
            || principal.role_template == RoleTemplate::Owner;

        let action = PolicyAction::CredentialManage {
            target_is_privileged,
        };
        let cred_str = credential_id.to_string();
        self.authorize_action(caller, action, approval_id, "credential", Some(&cred_str))
            .await?;

        let spec = if target_is_privileged {
            let aid = approval_id.ok_or_else(|| ApplicationError::ApprovalRequired {
                action: action.action_name().to_owned(),
                reason: "rotating privileged credentials requires human approval".to_owned(),
            })?;
            let payload_sha256 = sha256_canonical_json(&json!({
                "credential_id": cred_str,
                "operation": "rotate",
            }))?;
            Some(ApprovalConsumptionSpec {
                approval_id: aid,
                requesting_principal_id: caller.principal_id,
                expected_action: action.action_name().to_owned(),
                expected_resource_kind: "credential".to_owned(),
                expected_resource_ids: vec![cred_str],
                expected_payload_sha256: payload_sha256,
            })
        } else {
            None
        };

        let token = generate_api_token()?;
        let computed_expiry = new_expires_at.or_else(|| {
            self.default_token_ttl
                .and_then(|d| chrono::Duration::from_std(d).ok())
                .map(|d| Utc::now() + d)
        });
        self.repo
            .rotate_credential(
                RotateCredentialCommand {
                    credential_id,
                    new_label,
                    new_expires_at: computed_expiry,
                    actor_principal_id: caller.principal_id,
                },
                token,
                spec.as_ref(),
            )
            .await
    }

    pub async fn revoke_credential(
        &self,
        caller: &AuthenticatedPrincipal,
        credential_id: CredentialId,
        reason: String,
        approval_id: Option<ApprovalRequestId>,
    ) -> Result<ApiCredential, ApplicationError> {
        let existing = self
            .repo
            .get_credential(credential_id)
            .await?
            .ok_or_else(|| {
                ApplicationError::Domain(DomainError::NotFound {
                    entity: "credential",
                    id: credential_id.to_string(),
                })
            })?;
        let principal = self
            .repo
            .get_principal(existing.principal_id)
            .await?
            .ok_or_else(|| {
                ApplicationError::Domain(DomainError::NotFound {
                    entity: "principal",
                    id: existing.principal_id.to_string(),
                })
            })?;
        let effective =
            intersect_capabilities(&principal.capabilities, existing.assigned_scopes.as_ref());
        let target_is_privileged = effective.iter().any(|c| c.is_privileged())
            || principal.role_template == RoleTemplate::Owner;

        let action = PolicyAction::CredentialManage {
            target_is_privileged,
        };
        let cred_str = credential_id.to_string();
        self.authorize_action(caller, action, approval_id, "credential", Some(&cred_str))
            .await?;

        let spec = if target_is_privileged {
            let aid = approval_id.ok_or_else(|| ApplicationError::ApprovalRequired {
                action: action.action_name().to_owned(),
                reason: "revoking privileged credentials requires human approval".to_owned(),
            })?;
            let payload_sha256 = sha256_canonical_json(&json!({
                "credential_id": cred_str,
                "operation": "revoke",
            }))?;
            Some(ApprovalConsumptionSpec {
                approval_id: aid,
                requesting_principal_id: caller.principal_id,
                expected_action: action.action_name().to_owned(),
                expected_resource_kind: "credential".to_owned(),
                expected_resource_ids: vec![cred_str],
                expected_payload_sha256: payload_sha256,
            })
        } else {
            None
        };

        self.repo
            .revoke_credential(
                RevokeCredentialCommand {
                    credential_id,
                    reason,
                    actor_principal_id: caller.principal_id,
                },
                spec.as_ref(),
            )
            .await
    }

    pub async fn create_approval_request(
        &self,
        caller: &AuthenticatedPrincipal,
        cmd: CreateApprovalRequestCommand,
    ) -> Result<ApprovalRequest, ApplicationError> {
        self.authorize_action(
            caller,
            PolicyAction::ApprovalCreate,
            None,
            &cmd.resource_kind,
            cmd.resource_ids.first().map(String::as_str),
        )
        .await?;
        if cmd.resource_ids.is_empty() || cmd.reason.trim().is_empty() {
            return Err(ApplicationError::Domain(DomainError::Validation(
                "resource_ids and reason must be non-empty".to_owned(),
            )));
        }
        let payload_sha256 = sha256_canonical_json(&cmd.payload)?;
        let ttl = cmd.ttl.unwrap_or(self.default_approval_ttl);
        let ttl_chrono = chrono::Duration::from_std(ttl).map_err(|err| {
            ApplicationError::Domain(DomainError::Validation(format!(
                "invalid approval ttl: {err}"
            )))
        })?;
        let expires_at = Utc::now() + ttl_chrono;
        self.repo
            .create_approval_request(
                caller.principal_id,
                caller.principal_type,
                &cmd,
                &payload_sha256,
                expires_at,
            )
            .await
    }

    pub async fn decide_approval_request(
        &self,
        caller: &AuthenticatedPrincipal,
        approval_id: ApprovalRequestId,
        approve: bool,
        decision_reason: Option<&str>,
    ) -> Result<ApprovalRequest, ApplicationError> {
        let aid_str = approval_id.to_string();
        self.authorize_action(
            caller,
            PolicyAction::ApprovalDecide,
            None,
            "approval",
            Some(&aid_str),
        )
        .await?;
        self.repo
            .decide_approval_request(approval_id, caller, approve, decision_reason, Utc::now())
            .await
    }

    pub async fn list_principals(
        &self,
        caller: &AuthenticatedPrincipal,
    ) -> Result<Vec<Principal>, ApplicationError> {
        self.authorize_action(caller, PolicyAction::SecurityRead, None, "principal", None)
            .await?;
        self.repo.list_principals().await
    }

    pub async fn list_credentials(
        &self,
        caller: &AuthenticatedPrincipal,
        principal_id: PrincipalId,
    ) -> Result<Vec<ApiCredential>, ApplicationError> {
        let pid = principal_id.to_string();
        self.authorize_action(
            caller,
            PolicyAction::SecurityRead,
            None,
            "principal",
            Some(&pid),
        )
        .await?;
        self.repo.list_credentials(principal_id).await
    }

    pub async fn list_approvals(
        &self,
        caller: &AuthenticatedPrincipal,
        status: Option<ApprovalStatus>,
        limit: u32,
    ) -> Result<Vec<ApprovalRequest>, ApplicationError> {
        self.authorize_action(caller, PolicyAction::ApprovalRead, None, "approval", None)
            .await?;
        self.repo.list_approval_requests(status, limit).await
    }

    pub async fn get_approval(
        &self,
        caller: &AuthenticatedPrincipal,
        approval_id: ApprovalRequestId,
    ) -> Result<Option<ApprovalRequest>, ApplicationError> {
        let aid_str = approval_id.to_string();
        self.authorize_action(
            caller,
            PolicyAction::ApprovalRead,
            None,
            "approval",
            Some(&aid_str),
        )
        .await?;
        self.repo.get_approval_request(approval_id).await
    }

    pub async fn list_audit_events(
        &self,
        caller: &AuthenticatedPrincipal,
        limit: u32,
    ) -> Result<Vec<SecurityAuditEvent>, ApplicationError> {
        self.authorize_action(caller, PolicyAction::SecurityRead, None, "audit", None)
            .await?;
        self.repo.list_audit_events(limit).await
    }

    /// Executes an approval-gated permanent memory deletion atomically with approval consumption.
    pub async fn delete_memory_protected(
        &self,
        caller: &AuthenticatedPrincipal,
        memory_id: MemoryId,
        approval_id: ApprovalRequestId,
        fallback_event: &OutboxEvent,
    ) -> Result<bool, ApplicationError> {
        let exec = self.protected_executor.as_ref().ok_or_else(|| {
            ApplicationError::Configuration("protected memory executor unavailable".to_owned())
        })?;
        let mid = memory_id.to_string();
        let payload_sha256 = sha256_canonical_json(&json!({"memory_id": mid}))?;
        exec.delete_memory_with_approval(
            memory_id,
            fallback_event,
            &ApprovalConsumptionSpec {
                approval_id,
                requesting_principal_id: caller.principal_id,
                expected_action: PolicyAction::MemoryDelete.action_name().to_owned(),
                expected_resource_kind: "memory".to_owned(),
                expected_resource_ids: vec![mid],
                expected_payload_sha256: payload_sha256,
            },
        )
        .await
    }

    /// Executes an approval-gated memory archive atomically with approval consumption.
    pub async fn archive_memory_protected(
        &self,
        caller: &AuthenticatedPrincipal,
        memory_id: MemoryId,
        approval_id: ApprovalRequestId,
    ) -> Result<Option<MemoryArchiveTransition>, ApplicationError> {
        let exec = self.protected_executor.as_ref().ok_or_else(|| {
            ApplicationError::Configuration("protected memory executor unavailable".to_owned())
        })?;
        let mid = memory_id.to_string();
        let payload_sha256 = sha256_canonical_json(&json!({"memory_id": mid}))?;
        exec.archive_memory_with_approval(
            memory_id,
            &ApprovalConsumptionSpec {
                approval_id,
                requesting_principal_id: caller.principal_id,
                expected_action: PolicyAction::MemoryArchive.action_name().to_owned(),
                expected_resource_kind: "memory".to_owned(),
                expected_resource_ids: vec![mid],
                expected_payload_sha256: payload_sha256,
            },
        )
        .await
    }

    /// Executes an approval-gated memory versioning (for agents) atomically with approval consumption.
    pub async fn create_memory_version_protected(
        &self,
        caller: &AuthenticatedPrincipal,
        cmd: ProtectedVersionCommand<'_>,
    ) -> Result<MemoryVersionTransition, ApplicationError> {
        let exec = self.protected_executor.as_ref().ok_or_else(|| {
            ApplicationError::Configuration("protected memory executor unavailable".to_owned())
        })?;
        let mid = cmd.target_memory_id.to_string();
        let payload_sha256 = sha256_canonical_json(cmd.payload_for_hash)?;
        exec.create_memory_version_with_approval(
            cmd.target_memory_id,
            cmd.new_source,
            cmd.version_input,
            cmd.idempotency,
            &ApprovalConsumptionSpec {
                approval_id: cmd.approval_id,
                requesting_principal_id: caller.principal_id,
                expected_action: PolicyAction::MemoryVersion.action_name().to_owned(),
                expected_resource_kind: "memory".to_owned(),
                expected_resource_ids: vec![mid],
                expected_payload_sha256: payload_sha256,
            },
        )
        .await
    }

    /// Executes an approval-gated review resolution atomically with approval consumption.
    pub async fn resolve_review_protected(
        &self,
        caller: &AuthenticatedPrincipal,
        cmd: ResolveMemoryReviewCommand,
        prepared_version: Option<PreparedReviewVersionInput>,
        idempotency: Option<DeferredReviewIdempotency>,
        approval_id: ApprovalRequestId,
        payload_for_hash: &Value,
    ) -> Result<ResolveMemoryReviewOutcome, ApplicationError> {
        let exec = self.protected_executor.as_ref().ok_or_else(|| {
            ApplicationError::Configuration("protected memory executor unavailable".to_owned())
        })?;
        let rid = cmd.review_id.to_string();
        let expected_action = PolicyAction::ReviewResolve(cmd.decision)
            .action_name()
            .to_owned();
        let payload_sha256 = sha256_canonical_json(payload_for_hash)?;
        exec.resolve_review_with_approval(
            cmd,
            prepared_version,
            idempotency,
            &ApprovalConsumptionSpec {
                approval_id,
                requesting_principal_id: caller.principal_id,
                expected_action,
                expected_resource_kind: "review".to_owned(),
                expected_resource_ids: vec![rid],
                expected_payload_sha256: payload_sha256,
            },
        )
        .await
    }

    /// Executes an approval-gated duplicate archival atomically with approval consumption.
    pub async fn archive_duplicate_protected(
        &self,
        caller: &AuthenticatedPrincipal,
        cmd: ArchiveDuplicateRelationshipCommand,
        idempotency: Option<DeferredArchiveDuplicateIdempotency>,
        approval_id: ApprovalRequestId,
        payload_for_hash: &Value,
    ) -> Result<ArchiveDuplicateRelationshipOutcome, ApplicationError> {
        let exec = self.protected_executor.as_ref().ok_or_else(|| {
            ApplicationError::Configuration("protected memory executor unavailable".to_owned())
        })?;
        let rel_id = cmd.relationship_id.to_string();
        let payload_sha256 = sha256_canonical_json(payload_for_hash)?;
        exec.archive_duplicate_with_approval(
            cmd,
            idempotency,
            &ApprovalConsumptionSpec {
                approval_id,
                requesting_principal_id: caller.principal_id,
                expected_action: PolicyAction::DuplicateArchive.action_name().to_owned(),
                expected_resource_kind: "relationship".to_owned(),
                expected_resource_ids: vec![rel_id],
                expected_payload_sha256: payload_sha256,
            },
        )
        .await
    }

    /// Records a failed authentication attempt without logging secret token material.
    async fn record_auth_failure(
        &self,
        principal_id: Option<PrincipalId>,
        principal_type: Option<PrincipalType>,
        credential_id: Option<CredentialId>,
        reason: &str,
    ) {
        let _ = self
            .repo
            .append_audit_event(NewSecurityAuditEvent {
                event_type: "auth.token".to_owned(),
                outcome: SecurityAuditOutcome::Failed,
                principal_id,
                principal_type,
                credential_id,
                action: Some("auth.authenticate".to_owned()),
                resource_kind: Some("credential".to_owned()),
                resource_id: credential_id.map(|id| id.to_string()),
                approval_id: None,
                reason: Some(reason.to_owned()),
                metadata: json!({}),
            })
            .await;
    }
}

/// Unused helper markers kept explicit so lints do not strip exported security types.
#[allow(dead_code)]
fn _assert_types_send_sync() {
    fn assert_ss<T: Send + Sync>() {}
    assert_ss::<Principal>();
    assert_ss::<ApiCredential>();
    assert_ss::<ApprovalRequest>();
    assert_ss::<SecurityAuditEvent>();
    assert_ss::<OutboxEventId>();
    assert_ss::<ReviewActor>();
    assert_ss::<MemoryRelationshipId>();
    assert_ss::<MemoryReviewId>();
    assert_ss::<SecurityAuditEventId>();
    assert_ss::<MemoryReviewDecision>();
}
