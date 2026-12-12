use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode, header};
use chrono::{DateTime, Utc};
use pallavi_api::auth::{
    approval_payload_for_id, approval_payload_for_review_resolve, approval_payload_for_version,
};
use pallavi_api::build_router;
use pallavi_api::state::{AppState, MemoryServices, ReviewServices, SecurityServices};
use pallavi_application::{
    ApprovalConsumptionSpec, ArchiveDuplicateRelationshipCommand,
    ArchiveDuplicateRelationshipOutcome, ArchiveMemoryUseCase, BootstrapOwnerCommand,
    BootstrapOwnerOutcome, CheckReadinessUseCase, CreateApprovalRequestCommand,
    CreateCredentialCommand, CreateDuplicateRelationshipCommand, CreateManualMemoryUseCase,
    CreateMemoryReviewCommand, CreateMemoryReviewOutcome, CreateMemoryVersionUseCase,
    CreatePrincipalCommand, DeferredArchiveDuplicateIdempotency, DeferredRelationshipIdempotency,
    DeferredReviewIdempotency, DeferredVersionIdempotency, DeleteMemoryUseCase,
    DependencyCheckResult, DependencyHealthState, DependencyProbe, ExtractionHealth,
    ExtractionProvider, ExtractionRequest, ExtractionResponse, GetIngestionHealthUseCase,
    GetMemoryHistoryUseCase, GetMemoryUseCase, IdempotencyCompletion, IngestMemoryUseCase,
    ListMemoriesQuery, ListMemoriesUseCase, ListReviewsQuery, MemoryArchiveTransition, MemoryPage,
    MemoryRelationshipsSummary, MemoryRepository, MemoryReviewDetail, MemoryReviewPage,
    MemoryReviewStore, MemoryVersionTransition, NewSecurityAuditEvent, PreparedReviewVersionInput,
    ProtectedMemoryExecutor, ResolveMemoryReviewCommand, ResolveMemoryReviewOutcome,
    ReviewManagementUseCase, RevokeCredentialCommand, RotateCredentialCommand,
    SecurityGovernanceUseCase, SecurityRepository, TokenLookupResult, TransactionalMemoryStore,
    UpdatePrincipalCapabilitiesCommand,
};
use pallavi_domain::{
    ApiCredential, ApprovalRequest, ApprovalRequestId, ApprovalStatus, AuthenticatedPrincipal,
    Capability, CredentialId, CredentialStatus, DEFAULT_MAX_DOCUMENT_BYTES, DomainError,
    GeneratedToken, MemoryId, MemoryRecord, MemoryRelationship, MemoryRelationshipId,
    MemoryRelationshipType, MemoryReview, MemoryReviewDecision, MemoryReviewId, MemorySource,
    MemorySourceId, MemoryType, NewVersionInput, OutboxEvent, Principal, PrincipalId,
    PrincipalStatus, PrincipalType, RoleTemplate, SecurityAuditEvent, SecurityAuditEventId,
    compute_memory_fingerprint, generate_api_token, normalize_optional_reason,
};
use pallavi_infrastructure::CorsConfig;
use serde_json::{Value, json};
use tower::ServiceExt;
use uuid::Uuid;

struct UpProbe(&'static str);

#[async_trait]
impl DependencyProbe for UpProbe {
    fn name(&self) -> &'static str {
        self.0
    }

    async fn check_health(&self) -> DependencyCheckResult {
        DependencyCheckResult {
            name: self.0.to_owned(),
            state: DependencyHealthState::Up,
            latency_ms: 1,
            detail: "connected".to_owned(),
        }
    }
}

struct StubExtractor;

#[async_trait]
impl ExtractionProvider for StubExtractor {
    async fn extract(
        &self,
        _request: ExtractionRequest,
    ) -> Result<ExtractionResponse, ApplicationErrorPlaceholder> {
        unreachable!()
    }

    async fn health(&self) -> ExtractionHealth {
        ExtractionHealth {
            configured: false,
            available: false,
            status: "unconfigured".to_owned(),
            provider: None,
            model: None,
            prompt_version: Some("v2".to_owned()),
            detail: "not configured".to_owned(),
        }
    }
}

type ApplicationErrorPlaceholder = pallavi_application::ApplicationError;

#[derive(Default)]
struct InMemoryAllStore {
    sources: Mutex<HashMap<MemorySourceId, MemorySource>>,
    memories: Mutex<HashMap<MemoryId, MemoryRecord>>,
    reviews: Mutex<HashMap<MemoryReviewId, MemoryReview>>,
    relationships: Mutex<HashMap<MemoryRelationshipId, MemoryRelationship>>,
    principals: Mutex<HashMap<PrincipalId, Principal>>,
    credentials: Mutex<HashMap<CredentialId, (ApiCredential, String)>>,
    approvals: Mutex<HashMap<ApprovalRequestId, ApprovalRequest>>,
    audit_events: Mutex<Vec<SecurityAuditEvent>>,
}

#[async_trait]
impl MemoryRepository for InMemoryAllStore {
    async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationErrorPlaceholder> {
        self.memories
            .lock()
            .unwrap()
            .insert(memory.id, memory.clone());
        Ok(())
    }

    async fn find_by_id(
        &self,
        id: MemoryId,
    ) -> Result<Option<MemoryRecord>, ApplicationErrorPlaceholder> {
        Ok(self.memories.lock().unwrap().get(&id).cloned())
    }

    async fn list_recent(
        &self,
        _memory_type: Option<MemoryType>,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<MemoryRecord>, ApplicationErrorPlaceholder> {
        Ok(self
            .memories
            .lock()
            .unwrap()
            .values()
            .skip(offset as usize)
            .take(limit as usize)
            .cloned()
            .collect())
    }

    async fn list_page(
        &self,
        query: ListMemoriesQuery,
    ) -> Result<MemoryPage, ApplicationErrorPlaceholder> {
        let items: Vec<MemoryRecord> = self
            .memories
            .lock()
            .unwrap()
            .values()
            .filter(|m| query.include_historical || m.is_active())
            .cloned()
            .collect();
        let total = items.len() as u64;
        Ok(MemoryPage {
            items,
            total,
            limit: query.limit,
            offset: query.offset,
        })
    }

    async fn delete(&self, id: MemoryId) -> Result<bool, ApplicationErrorPlaceholder> {
        Ok(self.memories.lock().unwrap().remove(&id).is_some())
    }
}

#[async_trait]
impl TransactionalMemoryStore for InMemoryAllStore {
    async fn save_manual_memory(
        &self,
        source: Option<&MemorySource>,
        memory: &MemoryRecord,
        _event: &OutboxEvent,
        _idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationErrorPlaceholder> {
        if let Some(src) = source {
            self.sources.lock().unwrap().insert(src.id, src.clone());
        }
        self.memories
            .lock()
            .unwrap()
            .insert(memory.id, memory.clone());
        Ok(())
    }

    async fn save_ingested_batch(
        &self,
        _source: &MemorySource,
        _memories: &[MemoryRecord],
        _events: &[OutboxEvent],
        _idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationErrorPlaceholder> {
        Ok(())
    }

    async fn create_memory_version(
        &self,
        target_memory_id: MemoryId,
        new_source: Option<&MemorySource>,
        version_input: &NewVersionInput,
        _idempotency: Option<DeferredVersionIdempotency>,
    ) -> Result<MemoryVersionTransition, ApplicationErrorPlaceholder> {
        let mut mems = self.memories.lock().unwrap();
        let mut old =
            mems.get(&target_memory_id)
                .cloned()
                .ok_or_else(|| DomainError::NotFound {
                    entity: "memory",
                    id: target_memory_id.to_string(),
                })?;
        let new_ver = old.supersede_with_new_version(version_input.clone())?;
        if let Some(src) = new_source {
            self.sources.lock().unwrap().insert(src.id, src.clone());
        }
        mems.insert(old.id, old.clone());
        mems.insert(new_ver.id, new_ver.clone());
        Ok(MemoryVersionTransition {
            superseded_memory: old,
            new_version: new_ver,
            outbox_event_ids: vec![],
        })
    }

    async fn archive_memory_with_event(
        &self,
        memory_id: MemoryId,
    ) -> Result<Option<MemoryArchiveTransition>, ApplicationErrorPlaceholder> {
        let mut mems = self.memories.lock().unwrap();
        let Some(mut rec) = mems.get(&memory_id).cloned() else {
            return Ok(None);
        };
        rec.archive()?;
        mems.insert(rec.id, rec.clone());
        Ok(Some(MemoryArchiveTransition {
            archived_memory: rec,
            outbox_event_id: None,
            already_archived: false,
        }))
    }

    async fn delete_memory_with_event(
        &self,
        memory_id: MemoryId,
        _event: &OutboxEvent,
    ) -> Result<bool, ApplicationErrorPlaceholder> {
        Ok(self.memories.lock().unwrap().remove(&memory_id).is_some())
    }
}

#[async_trait]
impl MemoryReviewStore for InMemoryAllStore {
    async fn create_or_get_review(
        &self,
        _cmd: CreateMemoryReviewCommand,
    ) -> Result<CreateMemoryReviewOutcome, ApplicationErrorPlaceholder> {
        unreachable!()
    }

    async fn list_reviews(
        &self,
        query: ListReviewsQuery,
    ) -> Result<MemoryReviewPage, ApplicationErrorPlaceholder> {
        let items: Vec<MemoryReview> = self.reviews.lock().unwrap().values().cloned().collect();
        let total = items.len() as u64;
        Ok(MemoryReviewPage {
            items,
            total,
            limit: query.limit,
            offset: query.offset,
        })
    }

    async fn get_review_with_history(
        &self,
        review_id: MemoryReviewId,
    ) -> Result<Option<MemoryReviewDetail>, ApplicationErrorPlaceholder> {
        let rev = self.reviews.lock().unwrap().get(&review_id).cloned();
        Ok(rev.map(|r| {
            let tfp = r
                .target_memory_id
                .and_then(|id| self.memories.lock().unwrap().get(&id).cloned())
                .map(|m| compute_memory_fingerprint(&m));
            let cfp = r
                .candidate_memory_id
                .and_then(|id| self.memories.lock().unwrap().get(&id).cloned())
                .map(|m| compute_memory_fingerprint(&m));
            MemoryReviewDetail {
                review: r,
                currently_stale: false,
                current_target_fingerprint: tfp,
                current_candidate_fingerprint: cfp,
                decision_history: vec![],
            }
        }))
    }

    async fn resolve_review(
        &self,
        cmd: ResolveMemoryReviewCommand,
        _prepared_version: Option<PreparedReviewVersionInput>,
        _idempotency: Option<DeferredReviewIdempotency>,
    ) -> Result<ResolveMemoryReviewOutcome, ApplicationErrorPlaceholder> {
        let mut revs = self.reviews.lock().unwrap();
        let mut rev = revs
            .get(&cmd.review_id)
            .cloned()
            .ok_or_else(|| DomainError::NotFound {
                entity: "memory_review",
                id: cmd.review_id.to_string(),
            })?;
        rev.status = cmd.decision.target_status();
        rev.decision = Some(cmd.decision);
        rev.actor_id = Some(cmd.actor.actor_id);
        rev.actor_kind = Some(cmd.actor.actor_kind);
        rev.decided_at = Some(Utc::now());
        rev.version += 1;
        revs.insert(rev.id, rev.clone());
        Ok(ResolveMemoryReviewOutcome {
            review: rev,
            relationship: None,
            superseded_memory: None,
            new_version_memory: None,
            archived_memory: None,
            outbox_event_ids: vec![],
            decision_history: vec![],
        })
    }

    async fn create_duplicate_relationship(
        &self,
        cmd: CreateDuplicateRelationshipCommand,
        _idempotency: Option<DeferredRelationshipIdempotency>,
    ) -> Result<MemoryRelationship, ApplicationErrorPlaceholder> {
        let now = Utc::now();
        let rel = MemoryRelationship {
            id: MemoryRelationshipId::new(),
            canonical_memory_id: cmd.canonical_memory_id,
            duplicate_memory_id: cmd.duplicate_memory_id,
            relationship_type: MemoryRelationshipType::Duplicate,
            source_review_id: cmd.source_review_id,
            decision: MemoryReviewDecision::ConfirmedDuplicate,
            explanation: normalize_optional_reason("explanation", cmd.explanation.as_deref())?,
            actor_id: cmd.actor.actor_id,
            actor_kind: cmd.actor.actor_kind,
            confirmed_at: now,
            created_at: now,
        };
        self.relationships
            .lock()
            .unwrap()
            .insert(rel.id, rel.clone());
        Ok(rel)
    }

    async fn archive_duplicate_relationship(
        &self,
        cmd: ArchiveDuplicateRelationshipCommand,
        _idempotency: Option<DeferredArchiveDuplicateIdempotency>,
    ) -> Result<ArchiveDuplicateRelationshipOutcome, ApplicationErrorPlaceholder> {
        let rel = self
            .relationships
            .lock()
            .unwrap()
            .get(&cmd.relationship_id)
            .cloned()
            .ok_or_else(|| DomainError::NotFound {
                entity: "memory_relationship",
                id: cmd.relationship_id.to_string(),
            })?;
        let mut mems = self.memories.lock().unwrap();
        let canon = mems.get(&rel.canonical_memory_id).cloned().unwrap();
        let mut dup = mems.get(&rel.duplicate_memory_id).cloned().unwrap();
        dup.archive()?;
        mems.insert(dup.id, dup.clone());
        Ok(ArchiveDuplicateRelationshipOutcome {
            relationship: rel,
            canonical_memory: canon,
            archived_memory: dup,
            already_archived: false,
            outbox_event_id: None,
            updated_review: None,
        })
    }

    async fn list_relationships_for_memory(
        &self,
        memory_id: MemoryId,
    ) -> Result<MemoryRelationshipsSummary, ApplicationErrorPlaceholder> {
        Ok(MemoryRelationshipsSummary {
            memory_id,
            duplicate_relationships: vec![],
            reviews: vec![],
        })
    }

    async fn get_relationship(
        &self,
        relationship_id: MemoryRelationshipId,
    ) -> Result<Option<MemoryRelationship>, ApplicationErrorPlaceholder> {
        Ok(self
            .relationships
            .lock()
            .unwrap()
            .get(&relationship_id)
            .cloned())
    }

    async fn list_rescan_memory_ids(
        &self,
        _target_memory_id: Option<MemoryId>,
        _limit: u32,
    ) -> Result<Vec<MemoryId>, ApplicationErrorPlaceholder> {
        Ok(vec![])
    }
}

impl InMemoryAllStore {
    fn verify_and_consume_approval_in_mem(
        &self,
        spec: &ApprovalConsumptionSpec,
        live_fps: &[(String, String)],
    ) -> Result<(), ApplicationErrorPlaceholder> {
        let mut approvals = self.approvals.lock().unwrap();
        let mut req =
            approvals
                .get(&spec.approval_id)
                .cloned()
                .ok_or_else(|| DomainError::NotFound {
                    entity: "approval_request",
                    id: spec.approval_id.to_string(),
                })?;
        if req.requesting_principal_id != spec.requesting_principal_id {
            return Err(ApplicationErrorPlaceholder::Forbidden(
                "approval request belongs to another principal".to_owned(),
            ));
        }
        if req.status != ApprovalStatus::Approved {
            return Err(DomainError::Conflict(format!(
                "approval request is '{}'",
                req.status.as_str()
            ))
            .into());
        }
        if req.expires_at <= Utc::now() {
            return Err(DomainError::Conflict("approval expired".to_owned()).into());
        }
        if req.action != spec.expected_action
            || req.resource_kind != spec.expected_resource_kind
            || req.resource_ids != spec.expected_resource_ids
            || req.payload_sha256 != spec.expected_payload_sha256
        {
            return Err(DomainError::Conflict(
                "approval binding does not match requested action or payload".to_owned(),
            )
            .into());
        }
        for (mid, fp) in live_fps {
            match req.expected_fingerprints.get(mid) {
                Some(expected) if expected == fp => {}
                _ => {
                    return Err(DomainError::Conflict(
                        "memory fingerprint changed after approval was granted".to_owned(),
                    )
                    .into());
                }
            }
        }
        req.status = ApprovalStatus::Consumed;
        req.consumed_at = Some(Utc::now());
        approvals.insert(req.id, req);
        Ok(())
    }
}

#[async_trait]
impl SecurityRepository for InMemoryAllStore {
    async fn lookup_token_for_auth(
        &self,
        token_hash: &str,
        now: DateTime<Utc>,
    ) -> Result<TokenLookupResult, ApplicationErrorPlaceholder> {
        let creds = self.credentials.lock().unwrap();
        let Some((cred, stored_hash)) = creds.values().find(|(_, h)| h == token_hash).cloned()
        else {
            return Ok(TokenLookupResult::NotFound);
        };
        if cred.status != CredentialStatus::Active {
            return Ok(TokenLookupResult::Inactive {
                principal_id: cred.principal_id,
                credential_id: cred.id,
                reason: format!("credential is '{}'", cred.status.as_str()),
            });
        }
        if cred.expires_at.is_some_and(|e| e <= now) {
            return Ok(TokenLookupResult::Inactive {
                principal_id: cred.principal_id,
                credential_id: cred.id,
                reason: "credential has expired".to_owned(),
            });
        }
        let principal = self
            .principals
            .lock()
            .unwrap()
            .get(&cred.principal_id)
            .cloned()
            .unwrap();
        Ok(TokenLookupResult::Active {
            principal: Box::new(principal),
            credential: Box::new(cred),
            token_hash: stored_hash,
        })
    }

    async fn touch_credential_last_used(
        &self,
        credential_id: CredentialId,
        used_at: DateTime<Utc>,
    ) -> Result<(), ApplicationErrorPlaceholder> {
        if let Some((c, _)) = self.credentials.lock().unwrap().get_mut(&credential_id) {
            c.last_used_at = Some(used_at);
        }
        Ok(())
    }

    async fn bootstrap_owner(
        &self,
        cmd: BootstrapOwnerCommand,
        token: GeneratedToken,
    ) -> Result<BootstrapOwnerOutcome, ApplicationErrorPlaceholder> {
        let mut principals = self.principals.lock().unwrap();
        if let Some(existing) = principals.values().find(|p| p.is_bootstrap_owner) {
            return Ok(BootstrapOwnerOutcome::AlreadyBootstrapped {
                principal_id: existing.id,
                external_key: existing.external_key.clone(),
            });
        }
        let now = Utc::now();
        let p = Principal {
            id: PrincipalId::new(),
            external_key: cmd.external_key,
            display_name: cmd.display_name,
            principal_type: PrincipalType::Human,
            role_template: RoleTemplate::Owner,
            status: PrincipalStatus::Active,
            owner_principal_id: None,
            is_bootstrap_owner: true,
            capabilities: RoleTemplate::Owner.default_capabilities(),
            created_at: now,
            updated_at: now,
        };
        let cred = ApiCredential {
            id: CredentialId::new(),
            principal_id: p.id,
            label: cmd.credential_label,
            token_prefix: token.token_prefix.clone(),
            assigned_scopes: None,
            status: CredentialStatus::Active,
            expires_at: cmd.credential_expires_at,
            last_used_at: None,
            revoked_at: None,
            revoked_reason: None,
            rotated_to_credential_id: None,
            created_by_principal_id: Some(p.id),
            created_at: now,
        };
        principals.insert(p.id, p.clone());
        self.credentials
            .lock()
            .unwrap()
            .insert(cred.id, (cred.clone(), token.token_hash.clone()));
        Ok(BootstrapOwnerOutcome::Created {
            principal: Box::new(p),
            credential: Box::new(cred),
            token,
        })
    }

    async fn create_principal(
        &self,
        cmd: CreatePrincipalCommand,
        capabilities: &std::collections::BTreeSet<Capability>,
        _audit_actor: PrincipalId,
    ) -> Result<Principal, ApplicationErrorPlaceholder> {
        let now = Utc::now();
        let p = Principal {
            id: PrincipalId::new(),
            external_key: cmd.external_key,
            display_name: cmd.display_name,
            principal_type: cmd.principal_type,
            role_template: cmd.role_template,
            status: PrincipalStatus::Active,
            owner_principal_id: cmd.owner_principal_id,
            is_bootstrap_owner: false,
            capabilities: capabilities.clone(),
            created_at: now,
            updated_at: now,
        };
        self.principals.lock().unwrap().insert(p.id, p.clone());
        Ok(p)
    }

    async fn get_principal(
        &self,
        id: PrincipalId,
    ) -> Result<Option<Principal>, ApplicationErrorPlaceholder> {
        Ok(self.principals.lock().unwrap().get(&id).cloned())
    }

    async fn list_principals(&self) -> Result<Vec<Principal>, ApplicationErrorPlaceholder> {
        Ok(self.principals.lock().unwrap().values().cloned().collect())
    }

    async fn update_principal_capabilities(
        &self,
        cmd: UpdatePrincipalCapabilitiesCommand,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<Principal, ApplicationErrorPlaceholder> {
        if let Some(spec) = approval {
            self.verify_and_consume_approval_in_mem(spec, &[])?;
        }
        let mut principals = self.principals.lock().unwrap();
        let p = principals.get_mut(&cmd.principal_id).unwrap();
        p.capabilities = cmd.capabilities;
        p.updated_at = Utc::now();
        Ok(p.clone())
    }

    async fn create_credential(
        &self,
        cmd: CreateCredentialCommand,
        token: GeneratedToken,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<(ApiCredential, GeneratedToken), ApplicationErrorPlaceholder> {
        if let Some(spec) = approval {
            self.verify_and_consume_approval_in_mem(spec, &[])?;
        }
        let cred = ApiCredential {
            id: CredentialId::new(),
            principal_id: cmd.principal_id,
            label: cmd.label,
            token_prefix: token.token_prefix.clone(),
            assigned_scopes: cmd.assigned_scopes,
            status: CredentialStatus::Active,
            expires_at: cmd.expires_at,
            last_used_at: None,
            revoked_at: None,
            revoked_reason: None,
            rotated_to_credential_id: None,
            created_by_principal_id: cmd.created_by_principal_id,
            created_at: Utc::now(),
        };
        self.credentials
            .lock()
            .unwrap()
            .insert(cred.id, (cred.clone(), token.token_hash.clone()));
        Ok((cred, token))
    }

    async fn rotate_credential(
        &self,
        cmd: RotateCredentialCommand,
        token: GeneratedToken,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<(ApiCredential, GeneratedToken), ApplicationErrorPlaceholder> {
        if let Some(spec) = approval {
            self.verify_and_consume_approval_in_mem(spec, &[])?;
        }
        let mut creds = self.credentials.lock().unwrap();
        let (old, _) = creds.get_mut(&cmd.credential_id).unwrap();
        let new_id = CredentialId::new();
        old.status = CredentialStatus::Rotated;
        old.revoked_at = Some(Utc::now());
        old.rotated_to_credential_id = Some(new_id);
        let new_cred = ApiCredential {
            id: new_id,
            principal_id: old.principal_id,
            label: cmd.new_label.unwrap_or_else(|| "rotated".to_owned()),
            token_prefix: token.token_prefix.clone(),
            assigned_scopes: old.assigned_scopes.clone(),
            status: CredentialStatus::Active,
            expires_at: cmd.new_expires_at.or(old.expires_at),
            last_used_at: None,
            revoked_at: None,
            revoked_reason: None,
            rotated_to_credential_id: None,
            created_by_principal_id: Some(cmd.actor_principal_id),
            created_at: Utc::now(),
        };
        creds.insert(new_id, (new_cred.clone(), token.token_hash.clone()));
        Ok((new_cred, token))
    }

    async fn revoke_credential(
        &self,
        cmd: RevokeCredentialCommand,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<ApiCredential, ApplicationErrorPlaceholder> {
        if let Some(spec) = approval {
            self.verify_and_consume_approval_in_mem(spec, &[])?;
        }
        let mut creds = self.credentials.lock().unwrap();
        let (cred, _) = creds.get_mut(&cmd.credential_id).unwrap();
        cred.status = CredentialStatus::Revoked;
        cred.revoked_at = Some(Utc::now());
        cred.revoked_reason = Some(cmd.reason);
        Ok(cred.clone())
    }

    async fn list_credentials(
        &self,
        principal_id: PrincipalId,
    ) -> Result<Vec<ApiCredential>, ApplicationErrorPlaceholder> {
        Ok(self
            .credentials
            .lock()
            .unwrap()
            .values()
            .filter(|(c, _)| c.principal_id == principal_id)
            .map(|(c, _)| c.clone())
            .collect())
    }

    async fn get_credential(
        &self,
        credential_id: CredentialId,
    ) -> Result<Option<ApiCredential>, ApplicationErrorPlaceholder> {
        Ok(self
            .credentials
            .lock()
            .unwrap()
            .get(&credential_id)
            .map(|(c, _)| c.clone()))
    }

    async fn create_approval_request(
        &self,
        requesting_principal_id: PrincipalId,
        _requesting_principal_type: PrincipalType,
        cmd: &CreateApprovalRequestCommand,
        payload_sha256: &str,
        expires_at: DateTime<Utc>,
    ) -> Result<ApprovalRequest, ApplicationErrorPlaceholder> {
        let req = ApprovalRequest {
            id: ApprovalRequestId::new(),
            requesting_principal_id,
            action: cmd.action.clone(),
            resource_kind: cmd.resource_kind.clone(),
            resource_ids: cmd.resource_ids.clone(),
            expected_fingerprints: cmd.expected_fingerprints.clone(),
            payload_sha256: payload_sha256.to_owned(),
            reason: cmd.reason.clone(),
            status: ApprovalStatus::Pending,
            decided_by_principal_id: None,
            decision_reason: None,
            decided_at: None,
            consumed_at: None,
            expires_at,
            created_at: Utc::now(),
        };
        self.approvals.lock().unwrap().insert(req.id, req.clone());
        Ok(req)
    }

    async fn decide_approval_request(
        &self,
        approval_id: ApprovalRequestId,
        decider: &AuthenticatedPrincipal,
        approve: bool,
        decision_reason: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<ApprovalRequest, ApplicationErrorPlaceholder> {
        let mut approvals = self.approvals.lock().unwrap();
        let req = approvals.get_mut(&approval_id).unwrap();
        if req.status != ApprovalStatus::Pending {
            return Err(DomainError::Conflict("approval already decided".to_owned()).into());
        }
        req.status = if approve {
            ApprovalStatus::Approved
        } else {
            ApprovalStatus::Rejected
        };
        req.decided_by_principal_id = Some(decider.principal_id);
        req.decision_reason = decision_reason.map(ToOwned::to_owned);
        req.decided_at = Some(now);
        Ok(req.clone())
    }

    async fn get_approval_request(
        &self,
        id: ApprovalRequestId,
    ) -> Result<Option<ApprovalRequest>, ApplicationErrorPlaceholder> {
        Ok(self.approvals.lock().unwrap().get(&id).cloned())
    }

    async fn list_approval_requests(
        &self,
        _status: Option<ApprovalStatus>,
        _limit: u32,
    ) -> Result<Vec<ApprovalRequest>, ApplicationErrorPlaceholder> {
        Ok(self.approvals.lock().unwrap().values().cloned().collect())
    }

    async fn append_audit_event(
        &self,
        event: NewSecurityAuditEvent,
    ) -> Result<(), ApplicationErrorPlaceholder> {
        self.audit_events.lock().unwrap().push(SecurityAuditEvent {
            id: SecurityAuditEventId::new(),
            event_type: event.event_type,
            outcome: event.outcome,
            principal_id: event.principal_id,
            principal_type: event.principal_type,
            credential_id: event.credential_id,
            action: event.action,
            resource_kind: event.resource_kind,
            resource_id: event.resource_id,
            approval_id: event.approval_id,
            reason: event.reason,
            metadata: event.metadata,
            created_at: Utc::now(),
        });
        Ok(())
    }

    async fn list_audit_events(
        &self,
        _limit: u32,
    ) -> Result<Vec<SecurityAuditEvent>, ApplicationErrorPlaceholder> {
        Ok(self.audit_events.lock().unwrap().clone())
    }
}

#[async_trait]
impl ProtectedMemoryExecutor for InMemoryAllStore {
    async fn delete_memory_with_approval(
        &self,
        memory_id: MemoryId,
        _event: &OutboxEvent,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<bool, ApplicationErrorPlaceholder> {
        let existing = self.memories.lock().unwrap().get(&memory_id).cloned();
        let Some(rec) = existing else {
            return Ok(false);
        };
        let fp = compute_memory_fingerprint(&rec);
        self.verify_and_consume_approval_in_mem(approval, &[(memory_id.to_string(), fp)])?;
        Ok(self.memories.lock().unwrap().remove(&memory_id).is_some())
    }

    async fn archive_memory_with_approval(
        &self,
        memory_id: MemoryId,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<Option<MemoryArchiveTransition>, ApplicationErrorPlaceholder> {
        let existing = self.memories.lock().unwrap().get(&memory_id).cloned();
        let Some(mut rec) = existing else {
            return Ok(None);
        };
        let fp = compute_memory_fingerprint(&rec);
        self.verify_and_consume_approval_in_mem(approval, &[(memory_id.to_string(), fp)])?;
        rec.archive()?;
        self.memories.lock().unwrap().insert(rec.id, rec.clone());
        Ok(Some(MemoryArchiveTransition {
            archived_memory: rec,
            outbox_event_id: None,
            already_archived: false,
        }))
    }

    async fn create_memory_version_with_approval(
        &self,
        target_memory_id: MemoryId,
        new_source: Option<&MemorySource>,
        version_input: &NewVersionInput,
        idempotency: Option<DeferredVersionIdempotency>,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<MemoryVersionTransition, ApplicationErrorPlaceholder> {
        let existing = self
            .memories
            .lock()
            .unwrap()
            .get(&target_memory_id)
            .cloned()
            .ok_or_else(|| DomainError::NotFound {
                entity: "memory",
                id: target_memory_id.to_string(),
            })?;
        let fp = compute_memory_fingerprint(&existing);
        self.verify_and_consume_approval_in_mem(approval, &[(target_memory_id.to_string(), fp)])?;
        self.create_memory_version(target_memory_id, new_source, version_input, idempotency)
            .await
    }

    async fn resolve_review_with_approval(
        &self,
        cmd: ResolveMemoryReviewCommand,
        prepared_version: Option<PreparedReviewVersionInput>,
        idempotency: Option<DeferredReviewIdempotency>,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<ResolveMemoryReviewOutcome, ApplicationErrorPlaceholder> {
        let rev = self
            .reviews
            .lock()
            .unwrap()
            .get(&cmd.review_id)
            .cloned()
            .unwrap();
        let tid = rev.target_memory_id.unwrap();
        let cid = rev.candidate_memory_id.unwrap();
        let tfp = compute_memory_fingerprint(self.memories.lock().unwrap().get(&tid).unwrap());
        let cfp = compute_memory_fingerprint(self.memories.lock().unwrap().get(&cid).unwrap());
        self.verify_and_consume_approval_in_mem(
            approval,
            &[(tid.to_string(), tfp), (cid.to_string(), cfp)],
        )?;
        self.resolve_review(cmd, prepared_version, idempotency)
            .await
    }

    async fn archive_duplicate_with_approval(
        &self,
        cmd: ArchiveDuplicateRelationshipCommand,
        idempotency: Option<DeferredArchiveDuplicateIdempotency>,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<ArchiveDuplicateRelationshipOutcome, ApplicationErrorPlaceholder> {
        let rel = self
            .relationships
            .lock()
            .unwrap()
            .get(&cmd.relationship_id)
            .cloned()
            .unwrap();
        let cfp = compute_memory_fingerprint(
            self.memories
                .lock()
                .unwrap()
                .get(&rel.canonical_memory_id)
                .unwrap(),
        );
        let dfp = compute_memory_fingerprint(
            self.memories
                .lock()
                .unwrap()
                .get(&rel.duplicate_memory_id)
                .unwrap(),
        );
        self.verify_and_consume_approval_in_mem(
            approval,
            &[
                (rel.canonical_memory_id.to_string(), cfp),
                (rel.duplicate_memory_id.to_string(), dfp),
            ],
        )?;
        self.archive_duplicate_relationship(cmd, idempotency).await
    }
}

async fn setup_secured_app() -> (axum::Router, Arc<InMemoryAllStore>, String) {
    let store = Arc::new(InMemoryAllStore::default());
    let probes: Vec<Arc<dyn DependencyProbe>> = vec![Arc::new(UpProbe("postgres"))];
    let readiness = Arc::new(CheckReadinessUseCase::new(probes));
    let memory_services = MemoryServices {
        create_manual: Arc::new(CreateManualMemoryUseCase::new(store.clone())),
        create_version: Arc::new(CreateMemoryVersionUseCase::new(store.clone())),
        ingest: Arc::new(IngestMemoryUseCase::new(
            Arc::new(StubExtractor),
            store.clone(),
            DEFAULT_MAX_DOCUMENT_BYTES,
        )),
        get: Arc::new(GetMemoryUseCase::new(store.clone())),
        get_history: Arc::new(GetMemoryHistoryUseCase::new(store.clone())),
        list: Arc::new(ListMemoriesUseCase::new(store.clone())),
        archive: Arc::new(ArchiveMemoryUseCase::new(store.clone())),
        delete: Arc::new(DeleteMemoryUseCase::new(store.clone(), store.clone())),
        ingestion_health: Arc::new(GetIngestionHealthUseCase::new(Arc::new(StubExtractor))),
        idempotency: None,
        max_document_bytes: DEFAULT_MAX_DOCUMENT_BYTES,
    };
    let review_manager = Arc::new(ReviewManagementUseCase::new(store.clone(), store.clone()));
    let sec_uc = Arc::new(SecurityGovernanceUseCase::new(
        store.clone(),
        Some(store.clone()),
        None,
        Duration::from_secs(900),
    ));
    let BootstrapOwnerOutcome::Created { token, .. } = sec_uc
        .bootstrap_owner("owner", "Owner", "init")
        .await
        .unwrap()
    else {
        panic!("expected owner bootstrap");
    };
    let owner_token = token.expose_once().to_owned();

    let state = AppState::with_memory_services(readiness, memory_services)
        .with_security_services(SecurityServices {
            use_case: sec_uc,
            repo: store.clone(),
            auth_enabled: true,
        })
        .with_review_services(ReviewServices {
            manager: review_manager,
            rescan: Arc::new(pallavi_application::RescanReviewsUseCase::new(
                store.clone(),
                Arc::new(ReviewManagementUseCase::new(store.clone(), store.clone())),
                Arc::new(pallavi_application::AnalyzeMemoryUseCase::new(
                    store.clone(),
                    Arc::new(pallavi_application::SearchMemoriesUseCase::new(
                        Arc::new(DummyEmbedder),
                        Arc::new(DummyVec),
                        store.clone(),
                        pallavi_application::VectorCollectionSpec {
                            collection_name: "test".to_owned(),
                            dense_vector_name: "dense".to_owned(),
                            dense_dimension: 1024,
                            distance: pallavi_application::VectorDistanceMetric::Cosine,
                            sparse_vector_name: "sparse".to_owned(),
                            on_disk_payload: true,
                            sparse_use_idf: false,
                        },
                        60,
                    )),
                )),
            )),
            idempotency: None,
        });

    let router = build_router(
        state,
        &CorsConfig {
            allowed_origins: vec!["http://127.0.0.1:3000".to_owned()],
        },
        Duration::from_secs(5),
    )
    .unwrap();
    (router, store, owner_token)
}

struct DummyEmbedder;
#[async_trait]
impl pallavi_application::EmbeddingProvider for DummyEmbedder {
    async fn embed_batch(
        &self,
        _inputs: Vec<pallavi_application::EmbeddingInput>,
    ) -> Result<pallavi_application::EmbeddingBatchResult, ApplicationErrorPlaceholder> {
        unreachable!()
    }
    async fn health(&self) -> pallavi_application::EmbeddingHealth {
        unreachable!()
    }
}

struct DummyVec;
#[async_trait]
impl pallavi_application::VectorStore for DummyVec {
    async fn ensure_collection(
        &self,
        _spec: &pallavi_application::VectorCollectionSpec,
    ) -> Result<bool, ApplicationErrorPlaceholder> {
        Ok(false)
    }
    async fn collection_status(
        &self,
        _spec: &str,
    ) -> Result<pallavi_application::VectorCollectionStatus, ApplicationErrorPlaceholder> {
        unreachable!()
    }
    async fn upsert_points(
        &self,
        _collection: &str,
        _points: Vec<pallavi_application::VectorUpsertPoint>,
    ) -> Result<(), ApplicationErrorPlaceholder> {
        Ok(())
    }
    async fn search(
        &self,
        _query: pallavi_application::VectorSearchQuery,
    ) -> Result<Vec<pallavi_application::VectorSearchHit>, ApplicationErrorPlaceholder> {
        Ok(vec![])
    }
    async fn search_dense(
        &self,
        _collection_name: &str,
        _dense_vector: Vec<f32>,
        _limit: u64,
        _filter: Option<&pallavi_application::VectorFilter>,
        _score_threshold: Option<f32>,
    ) -> Result<Vec<pallavi_application::VectorSearchHit>, ApplicationErrorPlaceholder> {
        Ok(vec![])
    }
    async fn search_sparse(
        &self,
        _collection_name: &str,
        _sparse_vector: pallavi_application::SparseVectorData,
        _limit: u64,
        _filter: Option<&pallavi_application::VectorFilter>,
        _score_threshold: Option<f32>,
    ) -> Result<Vec<pallavi_application::VectorSearchHit>, ApplicationErrorPlaceholder> {
        Ok(vec![])
    }
    async fn delete_by_memory_id(
        &self,
        _collection: &str,
        _id: MemoryId,
    ) -> Result<(), ApplicationErrorPlaceholder> {
        Ok(())
    }
}

async fn send_req(
    app: &axum::Router,
    method: Method,
    uri: &str,
    token: Option<&str>,
    approval_id: Option<Uuid>,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(tok) = token {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    if let Some(aid) = approval_id {
        builder = builder.header("x-approval-id", aid.to_string());
    }
    let req = if let Some(json_body) = body {
        builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json_body.to_string()))
            .unwrap()
    } else {
        builder.body(Body::empty()).unwrap()
    };
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let val = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    (status, val)
}

#[tokio::test]
async fn rejects_unauthenticated_invalid_revoked_rotated_and_expired_tokens() {
    let (app, store, owner_token) = setup_secured_app().await;

    let (live_st, _) = send_req(&app, Method::GET, "/api/v1/health/live", None, None, None).await;
    assert_eq!(live_st, StatusCode::OK);
    let (st, _) = send_req(&app, Method::GET, "/api/v1/memories", None, None, None).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let (st, _) = send_req(
        &app,
        Method::GET,
        "/api/v1/memories",
        Some("plv_tok_deadbeef"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    let (st, me) = send_req(
        &app,
        Method::GET,
        "/api/v1/security/me",
        Some(&owner_token),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(me["role_template"], "owner");

    verify_token_rotation_revocation_and_expiry(&app, &store, &owner_token).await;
}

async fn verify_token_rotation_revocation_and_expiry(
    app: &axum::Router,
    store: &InMemoryAllStore,
    owner_token: &str,
) {
    let (st, user) = send_req(
        app,
        Method::POST,
        "/api/v1/security/principals",
        Some(owner_token),
        None,
        Some(json!({
            "external_key": "priya",
            "display_name": "Priya",
            "principal_type": "human",
            "role_template": "human_user"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let user_id = user["id"].as_str().unwrap();

    // Full HumanUser token carries privileged memory:delete scope -> requires human approval
    let (priv_st, _) = send_req(
        app,
        Method::POST,
        "/api/v1/security/credentials",
        Some(owner_token),
        None,
        Some(json!({"principal_id": user_id, "label": "laptop-full"})),
    )
    .await;
    assert_eq!(priv_st, StatusCode::PRECONDITION_REQUIRED);

    // Scoped non-privileged credential can be minted directly and rotated/revoked cleanly
    let (st, issued) = send_req(
        app,
        Method::POST,
        "/api/v1/security/credentials",
        Some(owner_token),
        None,
        Some(json!({
            "principal_id": user_id,
            "label": "laptop",
            "assigned_scopes": ["memory:read", "memory:search"]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let cred_id = issued["credential"]["id"].as_str().unwrap();
    let tok1 = issued["api_token"].as_str().unwrap().to_owned();
    verify_rotation_and_revocation(app, owner_token, cred_id, &tok1).await;
    verify_expired_token_rejected(app, store, user_id).await;
}

async fn verify_rotation_and_revocation(
    app: &axum::Router,
    owner_token: &str,
    cred_id: &str,
    tok1: &str,
) {
    let (st, rotated) = send_req(
        app,
        Method::POST,
        &format!("/api/v1/security/credentials/{cred_id}/rotate"),
        Some(owner_token),
        None,
        Some(json!({"new_label": "laptop-v2"})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let new_cred_id = rotated["credential"]["id"].as_str().unwrap();
    let tok2 = rotated["api_token"].as_str().unwrap().to_owned();
    assert_eq!(
        send_req(
            app,
            Method::GET,
            "/api/v1/security/me",
            Some(tok1),
            None,
            None
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        send_req(
            app,
            Method::GET,
            "/api/v1/security/me",
            Some(&tok2),
            None,
            None
        )
        .await
        .0,
        StatusCode::OK
    );

    let (st, _) = send_req(
        app,
        Method::POST,
        &format!("/api/v1/security/credentials/{new_cred_id}/revoke"),
        Some(owner_token),
        None,
        Some(json!({"reason": "lost laptop"})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        send_req(
            app,
            Method::GET,
            "/api/v1/security/me",
            Some(&tok2),
            None,
            None
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED
    );
}

async fn verify_expired_token_rejected(
    app: &axum::Router,
    store: &InMemoryAllStore,
    user_id: &str,
) {
    let expired_tok = generate_api_token().unwrap();
    let exp_cred_id = CredentialId::new();
    let p_uuid = Uuid::parse_str(user_id).unwrap();
    store.credentials.lock().unwrap().insert(
        exp_cred_id,
        (
            ApiCredential {
                id: exp_cred_id,
                principal_id: PrincipalId(p_uuid),
                label: "expired".to_owned(),
                token_prefix: expired_tok.token_prefix.clone(),
                assigned_scopes: None,
                status: CredentialStatus::Active,
                expires_at: Some(Utc::now() - chrono::Duration::seconds(10)),
                last_used_at: None,
                revoked_at: None,
                revoked_reason: None,
                rotated_to_credential_id: None,
                created_by_principal_id: None,
                created_at: Utc::now(),
            },
            expired_tok.token_hash.clone(),
        ),
    );
    assert_eq!(
        send_req(
            app,
            Method::GET,
            "/api/v1/memories",
            Some(expired_tok.expose_once()),
            None,
            None,
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED
    );
}

#[tokio::test]
async fn agent_cannot_escalate_delete_approve_or_forge_review_actor() {
    let (app, _store, owner_token) = setup_secured_app().await;

    let (_, agent_principal) = send_req(
        &app,
        Method::POST,
        "/api/v1/security/principals",
        Some(&owner_token),
        None,
        Some(json!({
            "external_key": "agent-planner",
            "display_name": "Planner Agent",
            "principal_type": "agent",
            "role_template": "agent"
        })),
    )
    .await;
    let agent_id = agent_principal["id"].as_str().unwrap();
    let (_, agent_cred) = send_req(
        &app,
        Method::POST,
        "/api/v1/security/credentials",
        Some(&owner_token),
        None,
        Some(json!({"principal_id": agent_id, "label": "agent-tok"})),
    )
    .await;
    let agent_token = agent_cred["api_token"].as_str().unwrap();

    let (st, created_mem) = send_req(
        &app,
        Method::POST,
        "/api/v1/memories",
        Some(agent_token),
        None,
        Some(json!({
            "memory_type": "fact",
            "content": "Agent observed user compiles Rust projects daily."
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let mem_id = Uuid::parse_str(created_mem["memory"]["id"].as_str().unwrap()).unwrap();

    assert_eq!(
        send_req(
            &app,
            Method::DELETE,
            &format!("/api/v1/memories/{mem_id}"),
            Some(agent_token),
            None,
            None,
        )
        .await
        .0,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        send_req(
            &app,
            Method::PUT,
            &format!("/api/v1/security/principals/{agent_id}/capabilities"),
            Some(agent_token),
            None,
            Some(json!({"capabilities": ["security:manage", "memory:delete"]})),
        )
        .await
        .0,
        StatusCode::FORBIDDEN
    );

    verify_agent_version_approval_and_actor_binding(&app, &owner_token, agent_token, mem_id).await;
}

async fn verify_agent_version_approval_and_actor_binding(
    app: &axum::Router,
    owner_token: &str,
    agent_token: &str,
    mem_id: Uuid,
) {
    assert_eq!(
        send_req(
            app,
            Method::POST,
            &format!("/api/v1/memories/{mem_id}/versions"),
            Some(agent_token),
            None,
            Some(json!({"content": "Updated fact: compiles Rust + Python."})),
        )
        .await
        .0,
        StatusCode::PRECONDITION_REQUIRED
    );

    let payload =
        approval_payload_for_version(mem_id, "Updated fact: compiles Rust + Python.", None);
    let (st, approval_req) = send_req(
        app,
        Method::POST,
        "/api/v1/security/approvals",
        Some(agent_token),
        None,
        Some(json!({
            "action": "memory.version",
            "resource_kind": "memory",
            "resource_ids": [mem_id.to_string()],
            "payload": payload,
            "reason": "Refine observed tooling fact"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let approval_id = Uuid::parse_str(approval_req["id"].as_str().unwrap()).unwrap();

    assert_eq!(
        send_req(
            app,
            Method::POST,
            &format!("/api/v1/security/approvals/{approval_id}/approve"),
            Some(agent_token),
            None,
            Some(json!({"reason": "self-approve attempt"})),
        )
        .await
        .0,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        send_req(
            app,
            Method::POST,
            &format!("/api/v1/security/approvals/{approval_id}/approve"),
            Some(owner_token),
            None,
            Some(json!({"reason": "verified update"})),
        )
        .await
        .0,
        StatusCode::OK
    );

    assert_eq!(
        send_req(
            app,
            Method::POST,
            &format!("/api/v1/memories/{mem_id}/versions"),
            Some(agent_token),
            Some(approval_id),
            Some(json!({"content": "Updated fact: compiles Rust + Python."})),
        )
        .await
        .0,
        StatusCode::CREATED
    );
    assert_eq!(
        send_req(
            app,
            Method::POST,
            &format!("/api/v1/memories/{mem_id}/versions"),
            Some(agent_token),
            Some(approval_id),
            Some(json!({"content": "Updated fact: compiles Rust + Python."})),
        )
        .await
        .0,
        StatusCode::CONFLICT
    );
    verify_authenticated_actor_binding(app, owner_token, mem_id).await;
}

async fn verify_authenticated_actor_binding(app: &axum::Router, owner_token: &str, mem_id: Uuid) {
    let (_, m2) = send_req(
        app,
        Method::POST,
        "/api/v1/memories",
        Some(owner_token),
        None,
        Some(json!({"memory_type": "fact", "content": "Secondary fact"})),
    )
    .await;
    let m2_id = Uuid::parse_str(m2["memory"]["id"].as_str().unwrap()).unwrap();
    let (st, rev_rel) = send_req(
        app,
        Method::POST,
        "/api/v1/memories/duplicates",
        Some(owner_token),
        None,
        Some(json!({
            "canonical_memory_id": mem_id,
            "duplicate_memory_id": m2_id,
            "reviewer_label": "forged-admin"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    assert_eq!(rev_rel["relationship"]["actor_id"], "owner");
    assert_eq!(rev_rel["relationship"]["actor_kind"], "human_user");
    let _ = approval_payload_for_review_resolve;
}

#[tokio::test]
async fn destructive_delete_requires_approval_blocks_tampering_and_records_audit() {
    let (app, _store, owner_token) = setup_secured_app().await;

    let (_, created) = send_req(
        &app,
        Method::POST,
        "/api/v1/memories",
        Some(&owner_token),
        None,
        Some(json!({"memory_type": "preference", "content": "Sensitive record to protect"})),
    )
    .await;
    let mem_id = Uuid::parse_str(created["memory"]["id"].as_str().unwrap()).unwrap();

    let (st, err_body) = send_req(
        &app,
        Method::DELETE,
        &format!("/api/v1/memories/{mem_id}"),
        Some(&owner_token),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::PRECONDITION_REQUIRED);
    assert_eq!(err_body["error"]["code"], "approval_required");

    let (_, rej_req) = send_req(
        &app,
        Method::POST,
        "/api/v1/security/approvals",
        Some(&owner_token),
        None,
        Some(json!({
            "action": "memory.delete",
            "resource_kind": "memory",
            "resource_ids": [mem_id.to_string()],
            "payload": approval_payload_for_id("memory_id", mem_id),
            "reason": "test reject"
        })),
    )
    .await;
    let rej_id = Uuid::parse_str(rej_req["id"].as_str().unwrap()).unwrap();
    send_req(
        &app,
        Method::POST,
        &format!("/api/v1/security/approvals/{rej_id}/reject"),
        Some(&owner_token),
        None,
        Some(json!({"reason": "keep it"})),
    )
    .await;
    assert_eq!(
        send_req(
            &app,
            Method::DELETE,
            &format!("/api/v1/memories/{mem_id}"),
            Some(&owner_token),
            Some(rej_id),
            None,
        )
        .await
        .0,
        StatusCode::CONFLICT
    );

    let (_, ok_req) = send_req(
        &app,
        Method::POST,
        "/api/v1/security/approvals",
        Some(&owner_token),
        None,
        Some(json!({
            "action": "memory.delete",
            "resource_kind": "memory",
            "resource_ids": [mem_id.to_string()],
            "payload": approval_payload_for_id("memory_id", mem_id),
            "reason": "confirmed delete"
        })),
    )
    .await;
    let ok_id = Uuid::parse_str(ok_req["id"].as_str().unwrap()).unwrap();
    send_req(
        &app,
        Method::POST,
        &format!("/api/v1/security/approvals/{ok_id}/approve"),
        Some(&owner_token),
        None,
        Some(json!({})),
    )
    .await;

    let (st, del_resp) = send_req(
        &app,
        Method::DELETE,
        &format!("/api/v1/memories/{mem_id}"),
        Some(&owner_token),
        Some(ok_id),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(del_resp["deleted"], true);
    verify_audit_trail_non_empty(&app, &owner_token).await;
}

async fn verify_audit_trail_non_empty(app: &axum::Router, owner_token: &str) {
    let (st, audit) = send_req(
        app,
        Method::GET,
        "/api/v1/security/audit?limit=50",
        Some(owner_token),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_ne!(audit.as_array().unwrap().len(), 0);
}
