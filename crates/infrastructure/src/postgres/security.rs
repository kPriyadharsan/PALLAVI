use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use pallavi_application::{
    ApprovalConsumptionSpec, ArchiveDuplicateRelationshipCommand,
    ArchiveDuplicateRelationshipOutcome, BootstrapOwnerCommand, BootstrapOwnerOutcome,
    CreateApprovalRequestCommand, CreateCredentialCommand, CreatePrincipalCommand,
    DeferredArchiveDuplicateIdempotency, DeferredReviewIdempotency, DeferredVersionIdempotency,
    MemoryArchiveTransition, MemoryVersionTransition, NewSecurityAuditEvent,
    PreparedReviewVersionInput, ProtectedMemoryExecutor, ResolveMemoryReviewCommand,
    ResolveMemoryReviewOutcome, RevokeCredentialCommand, RotateCredentialCommand,
    SecurityRepository, TokenLookupResult, UpdatePrincipalCapabilitiesCommand,
};
use pallavi_domain::{
    ApiCredential, ApprovalRequest, ApprovalRequestId, ApprovalStatus, AuthenticatedPrincipal,
    Capability, CredentialId, CredentialStatus, DomainError, GeneratedToken, MemoryId,
    NewVersionInput, OutboxEvent, Principal, PrincipalId, PrincipalStatus, PrincipalType,
    RoleTemplate, SecurityAuditEvent, SecurityAuditEventId, SecurityAuditOutcome,
    compute_memory_fingerprint,
};
use serde_json::{Value, json};
use sqlx::postgres::PgRow;
use sqlx::{PgPool, Postgres, Row, Transaction};
use uuid::Uuid;

use super::reviews::{execute_archive_duplicate_tx, execute_resolve_review_tx};
use super::{
    archive_memory_with_event_tx, create_memory_version_tx, delete_memory_with_event_tx,
    fetch_memory_for_update_tx,
};
use pallavi_application::ApplicationError;

/// PostgreSQL repository and single-transaction executor for M06 security governance.
#[derive(Clone)]
pub struct PgSecurityStore {
    pool: PgPool,
}

impl PgSecurityStore {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

#[async_trait]
impl SecurityRepository for PgSecurityStore {
    async fn lookup_token_for_auth(
        &self,
        token_hash: &str,
        now: DateTime<Utc>,
    ) -> Result<TokenLookupResult, ApplicationError> {
        let cred_row = sqlx::query(
            r"
            SELECT
                c.id AS cred_id,
                c.principal_id,
                c.label,
                c.token_prefix,
                c.token_hash,
                c.assigned_scopes,
                c.status AS cred_status,
                c.expires_at,
                c.last_used_at,
                c.revoked_at,
                c.revoked_reason,
                c.rotated_to_credential_id,
                c.created_by_principal_id,
                c.created_at AS cred_created_at,
                p.external_key,
                p.display_name,
                p.principal_type,
                p.role_template,
                p.status AS principal_status,
                p.owner_principal_id,
                p.is_bootstrap_owner,
                p.created_at AS principal_created_at,
                p.updated_at AS principal_updated_at
            FROM api_credentials c
            JOIN principals p ON p.id = c.principal_id
            WHERE c.token_hash = $1
            ",
        )
        .bind(token_hash)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed querying credential hash");
            ApplicationError::Persistence("failed verifying credentials".to_owned())
        })?;

        let Some(row) = cred_row else {
            return Ok(TokenLookupResult::NotFound);
        };

        let credential = map_credential_row(&row)?;
        let principal_id = credential.principal_id;
        let principal_status =
            PrincipalStatus::from_str(row.try_get("principal_status").map_err(map_row_err)?)?;

        if credential.status != CredentialStatus::Active {
            return Ok(TokenLookupResult::Inactive {
                principal_id,
                credential_id: credential.id,
                reason: format!("credential is '{}'", credential.status.as_str()),
            });
        }
        if credential.expires_at.is_some_and(|exp| exp <= now) {
            return Ok(TokenLookupResult::Inactive {
                principal_id,
                credential_id: credential.id,
                reason: "credential has expired".to_owned(),
            });
        }
        if principal_status != PrincipalStatus::Active {
            return Ok(TokenLookupResult::Inactive {
                principal_id,
                credential_id: credential.id,
                reason: format!("principal is '{}'", principal_status.as_str()),
            });
        }

        let capabilities = load_principal_capabilities(&self.pool, principal_id).await?;
        let principal = map_joined_principal_row(&row, capabilities)?;
        let stored_hash: String = row.try_get("token_hash").map_err(map_row_err)?;
        Ok(TokenLookupResult::Active {
            principal: Box::new(principal),
            credential: Box::new(credential),
            token_hash: stored_hash,
        })
    }

    async fn touch_credential_last_used(
        &self,
        credential_id: CredentialId,
        used_at: DateTime<Utc>,
    ) -> Result<(), ApplicationError> {
        sqlx::query("UPDATE api_credentials SET last_used_at = $2 WHERE id = $1")
            .bind(credential_id.0)
            .bind(used_at)
            .execute(&self.pool)
            .await
            .map_err(|err| {
                tracing::error!(error = %err, credential_id = %credential_id, "failed updating credential last_used_at");
                ApplicationError::Persistence("failed updating credential timestamp".to_owned())
            })?;
        Ok(())
    }

    async fn bootstrap_owner(
        &self,
        cmd: BootstrapOwnerCommand,
        token: GeneratedToken,
    ) -> Result<BootstrapOwnerOutcome, ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "bootstrap owner").await?;

        if let Some(row) = sqlx::query(
            "SELECT id, external_key FROM principals WHERE is_bootstrap_owner = TRUE LIMIT 1 FOR UPDATE",
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed checking existing bootstrap owner");
            ApplicationError::Persistence("failed checking bootstrap state".to_owned())
        })? {
            let pid: Uuid = row.try_get("id").map_err(map_row_err)?;
            let external_key: String = row.try_get("external_key").map_err(map_row_err)?;
            tx.rollback().await.ok();
            return Ok(BootstrapOwnerOutcome::AlreadyBootstrapped {
                principal_id: PrincipalId(pid),
                external_key,
            });
        }

        let now = Utc::now();
        let owner_caps = RoleTemplate::Owner.default_capabilities();
        let principal = Principal {
            id: PrincipalId::new(),
            external_key: cmd.external_key,
            display_name: cmd.display_name,
            principal_type: PrincipalType::Human,
            role_template: RoleTemplate::Owner,
            status: PrincipalStatus::Active,
            owner_principal_id: None,
            is_bootstrap_owner: true,
            capabilities: owner_caps.clone(),
            created_at: now,
            updated_at: now,
        };
        insert_principal_tx(&mut tx, &principal, Some(principal.id)).await?;

        let credential = ApiCredential {
            id: CredentialId::new(),
            principal_id: principal.id,
            label: cmd.credential_label,
            token_prefix: token.token_prefix.clone(),
            assigned_scopes: None,
            status: CredentialStatus::Active,
            expires_at: cmd.credential_expires_at,
            last_used_at: None,
            revoked_at: None,
            revoked_reason: None,
            rotated_to_credential_id: None,
            created_by_principal_id: Some(principal.id),
            created_at: now,
        };
        insert_credential_tx(&mut tx, &credential, &token.token_hash).await?;

        append_audit_event_tx(
            &mut tx,
            NewSecurityAuditEvent {
                event_type: "bootstrap.owner.created".to_owned(),
                outcome: SecurityAuditOutcome::Success,
                principal_id: Some(principal.id),
                principal_type: Some(PrincipalType::Human),
                credential_id: Some(credential.id),
                action: Some("bootstrap.owner".to_owned()),
                resource_kind: Some("principal".to_owned()),
                resource_id: Some(principal.id.to_string()),
                approval_id: None,
                reason: Some("one-time local owner bootstrap".to_owned()),
                metadata: json!({
                    "external_key": principal.external_key,
                    "token_prefix": credential.token_prefix,
                }),
            },
        )
        .await?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing owner bootstrap");
            ApplicationError::Persistence("failed committing owner bootstrap".to_owned())
        })?;

        Ok(BootstrapOwnerOutcome::Created {
            principal: Box::new(principal),
            credential: Box::new(credential),
            token,
        })
    }

    async fn create_principal(
        &self,
        cmd: CreatePrincipalCommand,
        capabilities: &BTreeSet<Capability>,
        audit_actor: PrincipalId,
    ) -> Result<Principal, ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "create principal").await?;
        let now = Utc::now();
        let principal = Principal {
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
        insert_principal_tx(&mut tx, &principal, Some(audit_actor)).await?;

        append_audit_event_tx(
            &mut tx,
            NewSecurityAuditEvent {
                event_type: "principal.created".to_owned(),
                outcome: SecurityAuditOutcome::Success,
                principal_id: Some(audit_actor),
                principal_type: Some(PrincipalType::Human),
                credential_id: None,
                action: Some("security.create_principal".to_owned()),
                resource_kind: Some("principal".to_owned()),
                resource_id: Some(principal.id.to_string()),
                approval_id: None,
                reason: None,
                metadata: json!({
                    "created_external_key": principal.external_key,
                    "created_type": principal.principal_type.as_str(),
                    "role_template": principal.role_template.as_str(),
                }),
            },
        )
        .await?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing principal creation");
            ApplicationError::Persistence("failed creating principal".to_owned())
        })?;
        Ok(principal)
    }

    async fn get_principal(&self, id: PrincipalId) -> Result<Option<Principal>, ApplicationError> {
        let row = sqlx::query(
            r"
            SELECT id, external_key, display_name, principal_type, role_template,
                   status, owner_principal_id, is_bootstrap_owner, created_at, updated_at
            FROM principals
            WHERE id = $1
            ",
        )
        .bind(id.0)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, principal_id = %id, "failed querying principal");
            ApplicationError::Persistence("failed querying principal".to_owned())
        })?;
        let Some(row) = row else {
            return Ok(None);
        };
        let caps = load_principal_capabilities(&self.pool, id).await?;
        Ok(Some(map_principal_row(&row, caps)?))
    }

    async fn list_principals(&self) -> Result<Vec<Principal>, ApplicationError> {
        let rows = sqlx::query(
            r"
            SELECT id, external_key, display_name, principal_type, role_template,
                   status, owner_principal_id, is_bootstrap_owner, created_at, updated_at
            FROM principals
            ORDER BY created_at ASC, id ASC
            ",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed listing principals");
            ApplicationError::Persistence("failed listing principals".to_owned())
        })?;

        let cap_rows = sqlx::query("SELECT principal_id, capability FROM principal_capabilities")
            .fetch_all(&self.pool)
            .await
            .map_err(|err| {
                tracing::error!(error = %err, "failed listing principal capabilities");
                ApplicationError::Persistence("failed listing principal capabilities".to_owned())
            })?;

        let mut cap_map: BTreeMap<Uuid, BTreeSet<Capability>> = BTreeMap::new();
        for crow in cap_rows {
            let pid: Uuid = crow.try_get("principal_id").map_err(map_row_err)?;
            let cap_raw: String = crow.try_get("capability").map_err(map_row_err)?;
            let cap = Capability::from_str(&cap_raw)?;
            cap_map.entry(pid).or_default().insert(cap);
        }

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let pid: Uuid = row.try_get("id").map_err(map_row_err)?;
            let caps = cap_map.remove(&pid).unwrap_or_default();
            out.push(map_principal_row(&row, caps)?);
        }
        Ok(out)
    }

    async fn update_principal_capabilities(
        &self,
        cmd: UpdatePrincipalCapabilitiesCommand,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<Principal, ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "update principal capabilities").await?;

        if let Some(spec) = approval {
            consume_approval_in_tx(&mut tx, spec, &[]).await?;
        }

        let target_row = sqlx::query(
            r"
            SELECT id, external_key, display_name, principal_type, role_template,
                   status, owner_principal_id, is_bootstrap_owner, created_at, updated_at
            FROM principals WHERE id = $1 FOR UPDATE
            ",
        )
        .bind(cmd.principal_id.0)
        .fetch_optional(&mut *tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed locking principal");
            ApplicationError::Persistence("failed locking principal".to_owned())
        })?
        .ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "principal",
                id: cmd.principal_id.to_string(),
            })
        })?;
        let ptype =
            PrincipalType::from_str(target_row.try_get("principal_type").map_err(map_row_err)?)?;
        if ptype != PrincipalType::Human
            && cmd.capabilities.iter().any(|c| {
                matches!(
                    c,
                    Capability::SecurityManage
                        | Capability::CredentialsManage
                        | Capability::ApprovalsManage
                )
            })
        {
            tx.rollback().await.ok();
            return Err(ApplicationError::Forbidden(
                "non-human principals cannot be granted security governance or approval capabilities"
                    .to_owned(),
            ));
        }

        sqlx::query("DELETE FROM principal_capabilities WHERE principal_id = $1")
            .bind(cmd.principal_id.0)
            .execute(&mut *tx)
            .await
            .map_err(|err| {
                tracing::error!(error = %err, "failed replacing principal capabilities");
                ApplicationError::Persistence("failed updating capabilities".to_owned())
            })?;

        for cap in &cmd.capabilities {
            insert_principal_capability_tx(
                &mut tx,
                cmd.principal_id,
                *cap,
                Some(cmd.granted_by_principal_id),
            )
            .await?;
        }

        sqlx::query("UPDATE principals SET updated_at = NOW() WHERE id = $1")
            .bind(cmd.principal_id.0)
            .execute(&mut *tx)
            .await
            .map_err(|err| {
                tracing::error!(error = %err, "failed touching principal updated_at");
                ApplicationError::Persistence("failed updating principal".to_owned())
            })?;

        let cap_names: Vec<&str> = cmd.capabilities.iter().map(|c| c.as_str()).collect();
        append_audit_event_tx(
            &mut tx,
            NewSecurityAuditEvent {
                event_type: "principal.capabilities_updated".to_owned(),
                outcome: SecurityAuditOutcome::Success,
                principal_id: Some(cmd.granted_by_principal_id),
                principal_type: Some(PrincipalType::Human),
                credential_id: None,
                action: Some("principals.permissions.manage".to_owned()),
                resource_kind: Some("principal".to_owned()),
                resource_id: Some(cmd.principal_id.to_string()),
                approval_id: approval.map(|a| a.approval_id),
                reason: None,
                metadata: json!({"capabilities": cap_names}),
            },
        )
        .await?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing capability update");
            ApplicationError::Persistence("failed committing capability update".to_owned())
        })?;

        let updated = map_principal_row(&target_row, cmd.capabilities)?;
        Ok(updated)
    }

    async fn create_credential(
        &self,
        cmd: CreateCredentialCommand,
        token: GeneratedToken,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<(ApiCredential, GeneratedToken), ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "create credential").await?;
        if let Some(spec) = approval {
            consume_approval_in_tx(&mut tx, spec, &[]).await?;
        }
        let now = Utc::now();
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
            created_at: now,
        };
        insert_credential_tx(&mut tx, &cred, &token.token_hash).await?;

        append_audit_event_tx(
            &mut tx,
            NewSecurityAuditEvent {
                event_type: "credential.created".to_owned(),
                outcome: SecurityAuditOutcome::Success,
                principal_id: cmd.created_by_principal_id,
                principal_type: Some(PrincipalType::Human),
                credential_id: Some(cred.id),
                action: Some("credentials.manage".to_owned()),
                resource_kind: Some("credential".to_owned()),
                resource_id: Some(cred.id.to_string()),
                approval_id: approval.map(|a| a.approval_id),
                reason: None,
                metadata: json!({
                    "target_principal_id": cred.principal_id.0,
                    "token_prefix": cred.token_prefix,
                }),
            },
        )
        .await?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing credential creation");
            ApplicationError::Persistence("failed creating credential".to_owned())
        })?;
        Ok((cred, token))
    }

    async fn rotate_credential(
        &self,
        cmd: RotateCredentialCommand,
        token: GeneratedToken,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<(ApiCredential, GeneratedToken), ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "rotate credential").await?;
        if let Some(spec) = approval {
            consume_approval_in_tx(&mut tx, spec, &[]).await?;
        }
        let old = lock_credential_tx(&mut tx, cmd.credential_id).await?;
        if old.status != CredentialStatus::Active {
            tx.rollback().await.ok();
            return Err(ApplicationError::from(DomainError::Conflict(format!(
                "credential {} is '{}' and cannot be rotated",
                old.id,
                old.status.as_str()
            ))));
        }

        let now = Utc::now();
        let new_cred = ApiCredential {
            id: CredentialId::new(),
            principal_id: old.principal_id,
            label: cmd
                .new_label
                .unwrap_or_else(|| format!("{} (rotated)", old.label)),
            token_prefix: token.token_prefix.clone(),
            assigned_scopes: old.assigned_scopes.clone(),
            status: CredentialStatus::Active,
            expires_at: cmd.new_expires_at.or(old.expires_at),
            last_used_at: None,
            revoked_at: None,
            revoked_reason: None,
            rotated_to_credential_id: None,
            created_by_principal_id: Some(cmd.actor_principal_id),
            created_at: now,
        };
        insert_credential_tx(&mut tx, &new_cred, &token.token_hash).await?;

        sqlx::query(
            r"
            UPDATE api_credentials
            SET status = 'rotated',
                revoked_at = $2,
                revoked_reason = 'rotated to replacement credential',
                rotated_to_credential_id = $3
            WHERE id = $1
            ",
        )
        .bind(old.id.0)
        .bind(now)
        .bind(new_cred.id.0)
        .execute(&mut *tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, credential_id = %old.id, "failed marking rotated credential");
            ApplicationError::Persistence("failed rotating credential".to_owned())
        })?;

        append_audit_event_tx(
            &mut tx,
            NewSecurityAuditEvent {
                event_type: "credential.rotated".to_owned(),
                outcome: SecurityAuditOutcome::Success,
                principal_id: Some(cmd.actor_principal_id),
                principal_type: Some(PrincipalType::Human),
                credential_id: Some(new_cred.id),
                action: Some("credentials.manage".to_owned()),
                resource_kind: Some("credential".to_owned()),
                resource_id: Some(old.id.to_string()),
                approval_id: approval.map(|a| a.approval_id),
                reason: None,
                metadata: json!({
                    "replaced_credential_id": old.id.0,
                    "new_credential_id": new_cred.id.0,
                }),
            },
        )
        .await?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing credential rotation");
            ApplicationError::Persistence("failed committing credential rotation".to_owned())
        })?;
        Ok((new_cred, token))
    }

    async fn revoke_credential(
        &self,
        cmd: RevokeCredentialCommand,
        approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<ApiCredential, ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "revoke credential").await?;
        if let Some(spec) = approval {
            consume_approval_in_tx(&mut tx, spec, &[]).await?;
        }
        let mut existing = lock_credential_tx(&mut tx, cmd.credential_id).await?;
        if existing.status == CredentialStatus::Revoked {
            tx.rollback().await.ok();
            return Ok(existing);
        }
        let now = Utc::now();
        existing.status = CredentialStatus::Revoked;
        existing.revoked_at = Some(now);
        existing.revoked_reason = Some(cmd.reason.clone());

        sqlx::query(
            r"
            UPDATE api_credentials
            SET status = 'revoked', revoked_at = $2, revoked_reason = $3
            WHERE id = $1
            ",
        )
        .bind(existing.id.0)
        .bind(now)
        .bind(cmd.reason.as_str())
        .execute(&mut *tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, credential_id = %existing.id, "failed revoking credential");
            ApplicationError::Persistence("failed revoking credential".to_owned())
        })?;

        append_audit_event_tx(
            &mut tx,
            NewSecurityAuditEvent {
                event_type: "credential.revoked".to_owned(),
                outcome: SecurityAuditOutcome::Success,
                principal_id: Some(cmd.actor_principal_id),
                principal_type: Some(PrincipalType::Human),
                credential_id: Some(existing.id),
                action: Some("credentials.manage".to_owned()),
                resource_kind: Some("credential".to_owned()),
                resource_id: Some(existing.id.to_string()),
                approval_id: approval.map(|a| a.approval_id),
                reason: Some(cmd.reason),
                metadata: json!({"token_prefix": existing.token_prefix}),
            },
        )
        .await?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing credential revocation");
            ApplicationError::Persistence("failed revoking credential".to_owned())
        })?;
        Ok(existing)
    }

    async fn list_credentials(
        &self,
        principal_id: PrincipalId,
    ) -> Result<Vec<ApiCredential>, ApplicationError> {
        let rows = sqlx::query(
            r"
            SELECT
                id AS cred_id,
                principal_id,
                label,
                token_prefix,
                assigned_scopes,
                status AS cred_status,
                expires_at,
                last_used_at,
                revoked_at,
                revoked_reason,
                rotated_to_credential_id,
                created_by_principal_id,
                created_at AS cred_created_at
            FROM api_credentials
            WHERE principal_id = $1
            ORDER BY created_at DESC, id DESC
            ",
        )
        .bind(principal_id.0)
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, principal_id = %principal_id, "failed listing credentials");
            ApplicationError::Persistence("failed listing credentials".to_owned())
        })?;
        rows.iter().map(map_credential_row).collect()
    }

    async fn get_credential(
        &self,
        credential_id: CredentialId,
    ) -> Result<Option<ApiCredential>, ApplicationError> {
        let row = sqlx::query(
            r"
            SELECT
                id AS cred_id,
                principal_id,
                label,
                token_prefix,
                assigned_scopes,
                status AS cred_status,
                expires_at,
                last_used_at,
                revoked_at,
                revoked_reason,
                rotated_to_credential_id,
                created_by_principal_id,
                created_at AS cred_created_at
            FROM api_credentials
            WHERE id = $1
            ",
        )
        .bind(credential_id.0)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, credential_id = %credential_id, "failed reading credential");
            ApplicationError::Persistence("failed reading credential".to_owned())
        })?;
        row.as_ref().map(map_credential_row).transpose()
    }

    async fn create_approval_request(
        &self,
        requesting_principal_id: PrincipalId,
        requesting_principal_type: PrincipalType,
        cmd: &CreateApprovalRequestCommand,
        payload_sha256: &str,
        expires_at: DateTime<Utc>,
    ) -> Result<ApprovalRequest, ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "create approval request").await?;
        let now = Utc::now();
        let req = ApprovalRequest {
            id: ApprovalRequestId::new(),
            requesting_principal_id,
            action: cmd.action.trim().to_owned(),
            resource_kind: cmd.resource_kind.trim().to_owned(),
            resource_ids: cmd.resource_ids.clone(),
            expected_fingerprints: cmd.expected_fingerprints.clone(),
            payload_sha256: payload_sha256.to_owned(),
            reason: cmd.reason.trim().to_owned(),
            status: ApprovalStatus::Pending,
            decided_by_principal_id: None,
            decision_reason: None,
            decided_at: None,
            consumed_at: None,
            expires_at,
            created_at: now,
        };

        let resource_ids_json = serde_json::to_value(&req.resource_ids).map_err(|err| {
            ApplicationError::Domain(DomainError::Validation(format!(
                "invalid resource_ids: {err}"
            )))
        })?;
        let fp_json = serde_json::to_value(&req.expected_fingerprints).map_err(|err| {
            ApplicationError::Domain(DomainError::Validation(format!(
                "invalid expected_fingerprints: {err}"
            )))
        })?;

        sqlx::query(
            r"
            INSERT INTO approval_requests (
                id, requesting_principal_id, action, resource_kind, resource_ids,
                expected_fingerprints, payload_sha256, reason, status, expires_at, created_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, 'pending', $9, $10)
            ",
        )
        .bind(req.id.0)
        .bind(req.requesting_principal_id.0)
        .bind(&req.action)
        .bind(&req.resource_kind)
        .bind(resource_ids_json)
        .bind(fp_json)
        .bind(&req.payload_sha256)
        .bind(&req.reason)
        .bind(req.expires_at)
        .bind(req.created_at)
        .execute(&mut *tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed inserting approval request");
            ApplicationError::Persistence("failed persisting approval request".to_owned())
        })?;

        append_audit_event_tx(
            &mut tx,
            NewSecurityAuditEvent {
                event_type: "approval.requested".to_owned(),
                outcome: SecurityAuditOutcome::Success,
                principal_id: Some(requesting_principal_id),
                principal_type: Some(requesting_principal_type),
                credential_id: None,
                action: Some(req.action.clone()),
                resource_kind: Some(req.resource_kind.clone()),
                resource_id: req.resource_ids.first().cloned(),
                approval_id: Some(req.id),
                reason: Some(req.reason.clone()),
                metadata: json!({"expires_at": req.expires_at}),
            },
        )
        .await?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing approval request");
            ApplicationError::Persistence("failed committing approval request".to_owned())
        })?;
        Ok(req)
    }

    async fn decide_approval_request(
        &self,
        approval_id: ApprovalRequestId,
        decider: &AuthenticatedPrincipal,
        approve: bool,
        decision_reason: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<ApprovalRequest, ApplicationError> {
        if decider.principal_type != PrincipalType::Human {
            return Err(ApplicationError::Forbidden(
                "only human principals can approve or reject approval requests".to_owned(),
            ));
        }

        let mut tx = begin_security_tx(&self.pool, "decide approval request").await?;
        let mut req = lock_approval_row_tx(&mut tx, approval_id).await?;

        if req.status == ApprovalStatus::Pending && req.expires_at <= now {
            sqlx::query("UPDATE approval_requests SET status = 'expired' WHERE id = $1")
                .bind(req.id.0)
                .execute(&mut *tx)
                .await
                .map_err(|err| {
                    tracing::error!(error = %err, "failed marking expired approval");
                    ApplicationError::Persistence("failed updating approval request".to_owned())
                })?;
            tx.commit().await.ok();
            return Err(ApplicationError::from(DomainError::Conflict(
                "approval request has expired".to_owned(),
            )));
        }

        if req.status != ApprovalStatus::Pending {
            tx.rollback().await.ok();
            return Err(ApplicationError::from(DomainError::Conflict(format!(
                "approval request {} is '{}' and cannot be decided",
                req.id,
                req.status.as_str()
            ))));
        }

        let new_status = if approve {
            ApprovalStatus::Approved
        } else {
            ApprovalStatus::Rejected
        };
        let cleaned_reason = decision_reason
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

        req.status = new_status;
        req.decided_by_principal_id = Some(decider.principal_id);
        req.decision_reason.clone_from(&cleaned_reason);
        req.decided_at = Some(now);

        sqlx::query(
            r"
            UPDATE approval_requests
            SET status = $2,
                decided_by_principal_id = $3,
                decision_reason = $4,
                decided_at = $5
            WHERE id = $1
            ",
        )
        .bind(req.id.0)
        .bind(req.status.as_str())
        .bind(decider.principal_id.0)
        .bind(req.decision_reason.as_deref())
        .bind(now)
        .execute(&mut *tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed updating approval decision");
            ApplicationError::Persistence("failed saving approval decision".to_owned())
        })?;

        append_audit_event_tx(
            &mut tx,
            NewSecurityAuditEvent {
                event_type: if approve {
                    "approval.approved".to_owned()
                } else {
                    "approval.rejected".to_owned()
                },
                outcome: SecurityAuditOutcome::Success,
                principal_id: Some(decider.principal_id),
                principal_type: Some(decider.principal_type),
                credential_id: decider.credential_id,
                action: Some(req.action.clone()),
                resource_kind: Some(req.resource_kind.clone()),
                resource_id: req.resource_ids.first().cloned(),
                approval_id: Some(req.id),
                reason: cleaned_reason,
                metadata: json!({"requesting_principal_id": req.requesting_principal_id.0}),
            },
        )
        .await?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing approval decision");
            ApplicationError::Persistence("failed committing approval decision".to_owned())
        })?;
        Ok(req)
    }

    async fn get_approval_request(
        &self,
        id: ApprovalRequestId,
    ) -> Result<Option<ApprovalRequest>, ApplicationError> {
        let row = sqlx::query(
            r"
            SELECT id, requesting_principal_id, action, resource_kind, resource_ids,
                   expected_fingerprints, payload_sha256, reason, status,
                   decided_by_principal_id, decision_reason, decided_at, consumed_at,
                   expires_at, created_at
            FROM approval_requests
            WHERE id = $1
            ",
        )
        .bind(id.0)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed reading approval request");
            ApplicationError::Persistence("failed reading approval request".to_owned())
        })?;
        row.as_ref().map(map_approval_row).transpose()
    }

    async fn list_approval_requests(
        &self,
        status: Option<ApprovalStatus>,
        limit: u32,
    ) -> Result<Vec<ApprovalRequest>, ApplicationError> {
        let filter = status.map(|s| s.as_str().to_owned());
        let rows = sqlx::query(
            r"
            SELECT id, requesting_principal_id, action, resource_kind, resource_ids,
                   expected_fingerprints, payload_sha256, reason, status,
                   decided_by_principal_id, decision_reason, decided_at, consumed_at,
                   expires_at, created_at
            FROM approval_requests
            WHERE ($1::varchar IS NULL OR status = $1)
            ORDER BY created_at DESC, id DESC
            LIMIT $2
            ",
        )
        .bind(filter.as_deref())
        .bind(i64::from(limit.clamp(1, 200)))
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed listing approval requests");
            ApplicationError::Persistence("failed listing approval requests".to_owned())
        })?;
        rows.iter().map(map_approval_row).collect()
    }

    async fn append_audit_event(
        &self,
        event: NewSecurityAuditEvent,
    ) -> Result<(), ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "append security audit event").await?;
        append_audit_event_tx(&mut tx, event).await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing security audit event");
            ApplicationError::Persistence("failed committing security audit event".to_owned())
        })
    }

    async fn list_audit_events(
        &self,
        limit: u32,
    ) -> Result<Vec<SecurityAuditEvent>, ApplicationError> {
        let rows = sqlx::query(
            r"
            SELECT id, event_type, outcome, principal_id, principal_type, credential_id,
                   action, resource_kind, resource_id, approval_id, reason, metadata, created_at
            FROM security_audit_events
            ORDER BY created_at DESC, id DESC
            LIMIT $1
            ",
        )
        .bind(i64::from(limit.clamp(1, 500)))
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed listing security audit events");
            ApplicationError::Persistence("failed listing security audit events".to_owned())
        })?;
        rows.iter().map(map_audit_event_row).collect()
    }
}

#[async_trait]
impl ProtectedMemoryExecutor for PgSecurityStore {
    async fn delete_memory_with_approval(
        &self,
        memory_id: MemoryId,
        _event: &OutboxEvent,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<bool, ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "delete memory with approval").await?;
        let Some(existing) = fetch_memory_for_update_tx(&mut tx, memory_id).await? else {
            tx.rollback().await.ok();
            return Ok(false);
        };
        let fp = compute_memory_fingerprint(&existing);
        consume_approval_in_tx(&mut tx, approval, &[(memory_id.to_string(), fp)]).await?;

        let event = OutboxEvent::memory_deleted(existing.id, existing.source_id);
        let deleted = delete_memory_with_event_tx(&mut tx, memory_id, &event).await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing approval-gated delete");
            ApplicationError::Persistence("failed committing protected delete".to_owned())
        })?;
        Ok(deleted)
    }

    async fn archive_memory_with_approval(
        &self,
        memory_id: MemoryId,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<Option<MemoryArchiveTransition>, ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "archive memory with approval").await?;
        let Some(existing) = fetch_memory_for_update_tx(&mut tx, memory_id).await? else {
            tx.rollback().await.ok();
            return Ok(None);
        };
        let fp = compute_memory_fingerprint(&existing);
        consume_approval_in_tx(&mut tx, approval, &[(memory_id.to_string(), fp)]).await?;

        let transition = archive_memory_with_event_tx(&mut tx, memory_id).await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing approval-gated archive");
            ApplicationError::Persistence("failed committing protected archive".to_owned())
        })?;
        Ok(transition)
    }

    async fn create_memory_version_with_approval(
        &self,
        target_memory_id: MemoryId,
        new_source: Option<&pallavi_domain::MemorySource>,
        version_input: &NewVersionInput,
        idempotency: Option<DeferredVersionIdempotency>,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<MemoryVersionTransition, ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "version memory with approval").await?;
        let existing = fetch_memory_for_update_tx(&mut tx, target_memory_id)
            .await?
            .ok_or_else(|| {
                ApplicationError::from(DomainError::NotFound {
                    entity: "memory",
                    id: target_memory_id.to_string(),
                })
            })?;
        let fp = compute_memory_fingerprint(&existing);
        consume_approval_in_tx(&mut tx, approval, &[(target_memory_id.to_string(), fp)]).await?;

        let transition = create_memory_version_tx(
            &mut tx,
            target_memory_id,
            new_source,
            version_input,
            idempotency,
        )
        .await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing approval-gated version");
            ApplicationError::Persistence("failed committing protected version".to_owned())
        })?;
        Ok(transition)
    }

    async fn resolve_review_with_approval(
        &self,
        cmd: ResolveMemoryReviewCommand,
        prepared_version: Option<PreparedReviewVersionInput>,
        idempotency: Option<DeferredReviewIdempotency>,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<ResolveMemoryReviewOutcome, ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "resolve review with approval").await?;
        let (outcome, live_fingerprints) =
            execute_resolve_review_tx(&mut tx, cmd, prepared_version, idempotency).await?;
        consume_approval_in_tx(&mut tx, approval, &live_fingerprints).await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing approval-gated review resolution");
            ApplicationError::Persistence(
                "failed committing protected review resolution".to_owned(),
            )
        })?;
        Ok(outcome)
    }

    async fn archive_duplicate_with_approval(
        &self,
        cmd: ArchiveDuplicateRelationshipCommand,
        idempotency: Option<DeferredArchiveDuplicateIdempotency>,
        approval: &ApprovalConsumptionSpec,
    ) -> Result<ArchiveDuplicateRelationshipOutcome, ApplicationError> {
        let mut tx = begin_security_tx(&self.pool, "archive duplicate with approval").await?;
        let (outcome, live_fingerprints) =
            execute_archive_duplicate_tx(&mut tx, cmd, idempotency).await?;
        consume_approval_in_tx(&mut tx, approval, &live_fingerprints).await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing approval-gated duplicate archive");
            ApplicationError::Persistence(
                "failed committing protected duplicate archive".to_owned(),
            )
        })?;
        Ok(outcome)
    }
}

/// Validates and atomically consumes a single-use human approval inside an open transaction.
async fn consume_approval_in_tx(
    tx: &mut Transaction<'_, Postgres>,
    spec: &ApprovalConsumptionSpec,
    live_memory_fingerprints: &[(String, String)],
) -> Result<(), ApplicationError> {
    let req = lock_approval_row_tx(tx, spec.approval_id).await?;
    let now = Utc::now();

    if req.requesting_principal_id != spec.requesting_principal_id {
        return Err(ApplicationError::Forbidden(
            "approval request belongs to a different principal".to_owned(),
        ));
    }
    if req.status != ApprovalStatus::Approved {
        return Err(ApplicationError::from(DomainError::Conflict(format!(
            "approval request {} is '{}' and cannot be consumed",
            req.id,
            req.status.as_str()
        ))));
    }
    if req.expires_at <= now {
        return Err(ApplicationError::from(DomainError::Conflict(
            "approval request has expired".to_owned(),
        )));
    }
    verify_human_decider_tx(tx, req.decided_by_principal_id).await?;

    if req.action != spec.expected_action
        || req.resource_kind != spec.expected_resource_kind
        || req.resource_ids != spec.expected_resource_ids
        || req.payload_sha256 != spec.expected_payload_sha256
    {
        return Err(ApplicationError::from(DomainError::Conflict(
            "approval binding does not match requested action, resource IDs, or payload".to_owned(),
        )));
    }

    for (mem_id, live_fp) in live_memory_fingerprints {
        let expected_fp = req.expected_fingerprints.get(mem_id).ok_or_else(|| {
            ApplicationError::from(DomainError::Conflict(format!(
                "approval is missing expected memory fingerprint for '{mem_id}'; create a fresh approval"
            )))
        })?;
        if expected_fp != live_fp {
            return Err(ApplicationError::from(DomainError::Conflict(format!(
                "memory '{mem_id}' changed after approval was granted (stale fingerprint)"
            ))));
        }
    }

    sqlx::query(
        "UPDATE approval_requests SET status = 'consumed', consumed_at = $2 WHERE id = $1",
    )
    .bind(req.id.0)
    .bind(now)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, approval_id = %req.id, "failed consuming approval request");
        ApplicationError::Persistence("failed consuming approval request".to_owned())
    })?;

    append_audit_event_tx(
        tx,
        NewSecurityAuditEvent {
            event_type: "approval.consumed".to_owned(),
            outcome: SecurityAuditOutcome::Success,
            principal_id: Some(spec.requesting_principal_id),
            principal_type: None,
            credential_id: None,
            action: Some(spec.expected_action.clone()),
            resource_kind: Some(spec.expected_resource_kind.clone()),
            resource_id: spec.expected_resource_ids.first().cloned(),
            approval_id: Some(req.id),
            reason: Some("single-use human approval verified and consumed".to_owned()),
            metadata: json!({"decided_by": req.decided_by_principal_id.map(|p| p.0)}),
        },
    )
    .await
}

async fn verify_human_decider_tx(
    tx: &mut Transaction<'_, Postgres>,
    decided_by: Option<PrincipalId>,
) -> Result<(), ApplicationError> {
    let decider_id = decided_by.ok_or_else(|| {
        ApplicationError::Forbidden("approval is missing a verified human approver".to_owned())
    })?;
    let row = sqlx::query("SELECT principal_type, status FROM principals WHERE id = $1")
        .bind(decider_id.0)
        .fetch_optional(&mut **tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed verifying approval decider principal");
            ApplicationError::Persistence("failed verifying approval decider".to_owned())
        })?
        .ok_or_else(|| {
            ApplicationError::Forbidden("approval decider principal does not exist".to_owned())
        })?;
    let ptype = PrincipalType::from_str(row.try_get("principal_type").map_err(map_row_err)?)?;
    let pstatus = PrincipalStatus::from_str(row.try_get("status").map_err(map_row_err)?)?;
    if ptype != PrincipalType::Human || pstatus != PrincipalStatus::Active {
        return Err(ApplicationError::Forbidden(
            "approval must be decided by an active human principal".to_owned(),
        ));
    }
    Ok(())
}

async fn begin_security_tx<'a>(
    pool: &'a PgPool,
    label: &'static str,
) -> Result<Transaction<'a, Postgres>, ApplicationError> {
    pool.begin().await.map_err(|err| {
        tracing::error!(error = %err, operation = label, "failed starting security transaction");
        ApplicationError::Persistence("failed starting security transaction".to_owned())
    })
}

async fn insert_principal_tx(
    tx: &mut Transaction<'_, Postgres>,
    principal: &Principal,
    granted_by: Option<PrincipalId>,
) -> Result<(), ApplicationError> {
    sqlx::query(
        r"
        INSERT INTO principals (
            id, external_key, display_name, principal_type, role_template,
            status, owner_principal_id, is_bootstrap_owner, created_at, updated_at
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
        ",
    )
    .bind(principal.id.0)
    .bind(&principal.external_key)
    .bind(&principal.display_name)
    .bind(principal.principal_type.as_str())
    .bind(principal.role_template.as_str())
    .bind(principal.status.as_str())
    .bind(principal.owner_principal_id.map(|id| id.0))
    .bind(principal.is_bootstrap_owner)
    .bind(principal.created_at)
    .bind(principal.updated_at)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        if let sqlx::Error::Database(db_err) = &err
            && db_err.code().as_deref() == Some("23505")
        {
            return ApplicationError::from(DomainError::Conflict(format!(
                "principal '{}' already exists",
                principal.external_key
            )));
        }
        tracing::error!(error = %err, "failed inserting principal");
        ApplicationError::Persistence("failed persisting principal".to_owned())
    })?;

    for cap in &principal.capabilities {
        insert_principal_capability_tx(tx, principal.id, *cap, granted_by).await?;
    }
    Ok(())
}

async fn insert_principal_capability_tx(
    tx: &mut Transaction<'_, Postgres>,
    principal_id: PrincipalId,
    capability: Capability,
    granted_by: Option<PrincipalId>,
) -> Result<(), ApplicationError> {
    sqlx::query(
        r"
        INSERT INTO principal_capabilities (principal_id, capability, granted_by_principal_id)
        VALUES ($1, $2, $3)
        ON CONFLICT (principal_id, capability) DO NOTHING
        ",
    )
    .bind(principal_id.0)
    .bind(capability.as_str())
    .bind(granted_by.map(|id| id.0))
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, "failed inserting principal capability");
        ApplicationError::Persistence("failed persisting principal capability".to_owned())
    })?;
    Ok(())
}

async fn insert_credential_tx(
    tx: &mut Transaction<'_, Postgres>,
    cred: &ApiCredential,
    token_hash: &str,
) -> Result<(), ApplicationError> {
    let scopes_json = match &cred.assigned_scopes {
        Some(scopes) => {
            let names: Vec<&str> = scopes.iter().map(|c| c.as_str()).collect();
            Some(serde_json::to_value(names).map_err(|err| {
                ApplicationError::Domain(DomainError::Validation(format!(
                    "invalid assigned_scopes: {err}"
                )))
            })?)
        }
        None => None,
    };

    sqlx::query(
        r"
        INSERT INTO api_credentials (
            id, principal_id, label, token_prefix, token_hash, assigned_scopes,
            status, expires_at, created_by_principal_id, created_at
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
        ",
    )
    .bind(cred.id.0)
    .bind(cred.principal_id.0)
    .bind(&cred.label)
    .bind(&cred.token_prefix)
    .bind(token_hash)
    .bind(scopes_json)
    .bind(cred.status.as_str())
    .bind(cred.expires_at)
    .bind(cred.created_by_principal_id.map(|id| id.0))
    .bind(cred.created_at)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, "failed inserting API credential");
        ApplicationError::Persistence("failed persisting API credential".to_owned())
    })?;
    Ok(())
}

async fn lock_credential_tx(
    tx: &mut Transaction<'_, Postgres>,
    credential_id: CredentialId,
) -> Result<ApiCredential, ApplicationError> {
    let row = sqlx::query(
        r"
        SELECT
            id AS cred_id,
            principal_id,
            label,
            token_prefix,
            assigned_scopes,
            status AS cred_status,
            expires_at,
            last_used_at,
            revoked_at,
            revoked_reason,
            rotated_to_credential_id,
            created_by_principal_id,
            created_at AS cred_created_at
        FROM api_credentials
        WHERE id = $1
        FOR UPDATE
        ",
    )
    .bind(credential_id.0)
    .fetch_optional(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, "failed locking credential");
        ApplicationError::Persistence("failed locking credential".to_owned())
    })?
    .ok_or_else(|| {
        ApplicationError::from(DomainError::NotFound {
            entity: "credential",
            id: credential_id.to_string(),
        })
    })?;
    map_credential_row(&row)
}

async fn lock_approval_row_tx(
    tx: &mut Transaction<'_, Postgres>,
    approval_id: ApprovalRequestId,
) -> Result<ApprovalRequest, ApplicationError> {
    let row = sqlx::query(
        r"
        SELECT id, requesting_principal_id, action, resource_kind, resource_ids,
               expected_fingerprints, payload_sha256, reason, status,
               decided_by_principal_id, decision_reason, decided_at, consumed_at,
               expires_at, created_at
        FROM approval_requests
        WHERE id = $1
        FOR UPDATE
        ",
    )
    .bind(approval_id.0)
    .fetch_optional(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, "failed locking approval request");
        ApplicationError::Persistence("failed locking approval request".to_owned())
    })?
    .ok_or_else(|| {
        ApplicationError::from(DomainError::NotFound {
            entity: "approval_request",
            id: approval_id.to_string(),
        })
    })?;
    map_approval_row(&row)
}

async fn append_audit_event_tx(
    tx: &mut Transaction<'_, Postgres>,
    event: NewSecurityAuditEvent,
) -> Result<(), ApplicationError> {
    let id = SecurityAuditEventId::new();
    sqlx::query(
        r"
        INSERT INTO security_audit_events (
            id, event_type, outcome, principal_id, principal_type, credential_id,
            action, resource_kind, resource_id, approval_id, reason, metadata, created_at
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, NOW())
        ",
    )
    .bind(id.0)
    .bind(&event.event_type)
    .bind(event.outcome.as_str())
    .bind(event.principal_id.map(|id| id.0))
    .bind(event.principal_type.map(|p| p.as_str().to_owned()))
    .bind(event.credential_id.map(|id| id.0))
    .bind(event.action.as_deref())
    .bind(event.resource_kind.as_deref())
    .bind(event.resource_id.as_deref())
    .bind(event.approval_id.map(|id| id.0))
    .bind(event.reason.as_deref())
    .bind(event.metadata)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, event_type = %event.event_type, "failed inserting security audit event");
        ApplicationError::Persistence("failed persisting security audit event".to_owned())
    })?;
    Ok(())
}

async fn load_principal_capabilities(
    pool: &PgPool,
    principal_id: PrincipalId,
) -> Result<BTreeSet<Capability>, ApplicationError> {
    let rows = sqlx::query(
        "SELECT capability FROM principal_capabilities WHERE principal_id = $1",
    )
    .bind(principal_id.0)
    .fetch_all(pool)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, principal_id = %principal_id, "failed loading principal capabilities");
        ApplicationError::Persistence("failed loading principal capabilities".to_owned())
    })?;
    let mut caps = BTreeSet::new();
    for row in rows {
        let raw: String = row.try_get("capability").map_err(map_row_err)?;
        caps.insert(Capability::from_str(&raw)?);
    }
    Ok(caps)
}

fn map_principal_row(
    row: &PgRow,
    capabilities: BTreeSet<Capability>,
) -> Result<Principal, ApplicationError> {
    Ok(Principal {
        id: PrincipalId(row.try_get("id").map_err(map_row_err)?),
        external_key: row.try_get("external_key").map_err(map_row_err)?,
        display_name: row.try_get("display_name").map_err(map_row_err)?,
        principal_type: PrincipalType::from_str(
            row.try_get("principal_type").map_err(map_row_err)?,
        )?,
        role_template: RoleTemplate::from_str(row.try_get("role_template").map_err(map_row_err)?)?,
        status: PrincipalStatus::from_str(row.try_get("status").map_err(map_row_err)?)?,
        owner_principal_id: row
            .try_get::<Option<Uuid>, _>("owner_principal_id")
            .map_err(map_row_err)?
            .map(PrincipalId),
        is_bootstrap_owner: row.try_get("is_bootstrap_owner").map_err(map_row_err)?,
        capabilities,
        created_at: row.try_get("created_at").map_err(map_row_err)?,
        updated_at: row.try_get("updated_at").map_err(map_row_err)?,
    })
}

fn map_joined_principal_row(
    row: &PgRow,
    capabilities: BTreeSet<Capability>,
) -> Result<Principal, ApplicationError> {
    Ok(Principal {
        id: PrincipalId(row.try_get("principal_id").map_err(map_row_err)?),
        external_key: row.try_get("external_key").map_err(map_row_err)?,
        display_name: row.try_get("display_name").map_err(map_row_err)?,
        principal_type: PrincipalType::from_str(
            row.try_get("principal_type").map_err(map_row_err)?,
        )?,
        role_template: RoleTemplate::from_str(row.try_get("role_template").map_err(map_row_err)?)?,
        status: PrincipalStatus::from_str(row.try_get("principal_status").map_err(map_row_err)?)?,
        owner_principal_id: row
            .try_get::<Option<Uuid>, _>("owner_principal_id")
            .map_err(map_row_err)?
            .map(PrincipalId),
        is_bootstrap_owner: row.try_get("is_bootstrap_owner").map_err(map_row_err)?,
        capabilities,
        created_at: row.try_get("principal_created_at").map_err(map_row_err)?,
        updated_at: row.try_get("principal_updated_at").map_err(map_row_err)?,
    })
}

fn map_credential_row(row: &PgRow) -> Result<ApiCredential, ApplicationError> {
    let scopes_json: Option<Value> = row.try_get("assigned_scopes").map_err(map_row_err)?;
    let assigned_scopes = match scopes_json {
        None => None,
        Some(val) => {
            let names: Vec<String> = serde_json::from_value(val).map_err(|err| {
                ApplicationError::Persistence(format!("invalid credential scopes JSON: {err}"))
            })?;
            let mut set = BTreeSet::new();
            for name in names {
                set.insert(Capability::from_str(&name)?);
            }
            Some(set)
        }
    };
    Ok(ApiCredential {
        id: CredentialId(row.try_get("cred_id").map_err(map_row_err)?),
        principal_id: PrincipalId(row.try_get("principal_id").map_err(map_row_err)?),
        label: row.try_get("label").map_err(map_row_err)?,
        token_prefix: row.try_get("token_prefix").map_err(map_row_err)?,
        assigned_scopes,
        status: CredentialStatus::from_str(row.try_get("cred_status").map_err(map_row_err)?)?,
        expires_at: row.try_get("expires_at").map_err(map_row_err)?,
        last_used_at: row.try_get("last_used_at").map_err(map_row_err)?,
        revoked_at: row.try_get("revoked_at").map_err(map_row_err)?,
        revoked_reason: row.try_get("revoked_reason").map_err(map_row_err)?,
        rotated_to_credential_id: row
            .try_get::<Option<Uuid>, _>("rotated_to_credential_id")
            .map_err(map_row_err)?
            .map(CredentialId),
        created_by_principal_id: row
            .try_get::<Option<Uuid>, _>("created_by_principal_id")
            .map_err(map_row_err)?
            .map(PrincipalId),
        created_at: row.try_get("cred_created_at").map_err(map_row_err)?,
    })
}

fn map_approval_row(row: &PgRow) -> Result<ApprovalRequest, ApplicationError> {
    let res_ids_val: Value = row.try_get("resource_ids").map_err(map_row_err)?;
    let resource_ids: Vec<String> = serde_json::from_value(res_ids_val).map_err(|err| {
        ApplicationError::Persistence(format!("invalid approval resource_ids JSON: {err}"))
    })?;
    let fp_val: Value = row.try_get("expected_fingerprints").map_err(map_row_err)?;
    let expected_fingerprints: BTreeMap<String, String> =
        serde_json::from_value(fp_val).map_err(|err| {
            ApplicationError::Persistence(format!("invalid approval fingerprints JSON: {err}"))
        })?;
    Ok(ApprovalRequest {
        id: ApprovalRequestId(row.try_get("id").map_err(map_row_err)?),
        requesting_principal_id: PrincipalId(
            row.try_get("requesting_principal_id")
                .map_err(map_row_err)?,
        ),
        action: row.try_get("action").map_err(map_row_err)?,
        resource_kind: row.try_get("resource_kind").map_err(map_row_err)?,
        resource_ids,
        expected_fingerprints,
        payload_sha256: row.try_get("payload_sha256").map_err(map_row_err)?,
        reason: row.try_get("reason").map_err(map_row_err)?,
        status: ApprovalStatus::from_str(row.try_get("status").map_err(map_row_err)?)?,
        decided_by_principal_id: row
            .try_get::<Option<Uuid>, _>("decided_by_principal_id")
            .map_err(map_row_err)?
            .map(PrincipalId),
        decision_reason: row.try_get("decision_reason").map_err(map_row_err)?,
        decided_at: row.try_get("decided_at").map_err(map_row_err)?,
        consumed_at: row.try_get("consumed_at").map_err(map_row_err)?,
        expires_at: row.try_get("expires_at").map_err(map_row_err)?,
        created_at: row.try_get("created_at").map_err(map_row_err)?,
    })
}

fn map_audit_event_row(row: &PgRow) -> Result<SecurityAuditEvent, ApplicationError> {
    let ptype_raw: Option<String> = row.try_get("principal_type").map_err(map_row_err)?;
    let principal_type = ptype_raw
        .as_deref()
        .map(PrincipalType::from_str)
        .transpose()?;
    Ok(SecurityAuditEvent {
        id: SecurityAuditEventId(row.try_get("id").map_err(map_row_err)?),
        event_type: row.try_get("event_type").map_err(map_row_err)?,
        outcome: SecurityAuditOutcome::from_str(row.try_get("outcome").map_err(map_row_err)?)?,
        principal_id: row
            .try_get::<Option<Uuid>, _>("principal_id")
            .map_err(map_row_err)?
            .map(PrincipalId),
        principal_type,
        credential_id: row
            .try_get::<Option<Uuid>, _>("credential_id")
            .map_err(map_row_err)?
            .map(CredentialId),
        action: row.try_get("action").map_err(map_row_err)?,
        resource_kind: row.try_get("resource_kind").map_err(map_row_err)?,
        resource_id: row.try_get("resource_id").map_err(map_row_err)?,
        approval_id: row
            .try_get::<Option<Uuid>, _>("approval_id")
            .map_err(map_row_err)?
            .map(ApprovalRequestId),
        reason: row.try_get("reason").map_err(map_row_err)?,
        metadata: row.try_get("metadata").map_err(map_row_err)?,
        created_at: row.try_get("created_at").map_err(map_row_err)?,
    })
}

#[allow(clippy::needless_pass_by_value)]
fn map_row_err(err: sqlx::Error) -> ApplicationError {
    tracing::error!(error = %err, "unexpected database column decode failure");
    ApplicationError::Persistence("database row decode failed".to_owned())
}
