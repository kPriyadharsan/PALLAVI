use std::collections::HashSet;
use std::str::FromStr;

use async_trait::async_trait;
use chrono::Utc;
use pallavi_application::{
    ApplicationError, ArchiveDuplicateRelationshipCommand, ArchiveDuplicateRelationshipOutcome,
    CreateDuplicateRelationshipCommand, CreateMemoryReviewCommand, CreateMemoryReviewDisposition,
    CreateMemoryReviewOutcome, DeferredArchiveDuplicateIdempotency,
    DeferredRelationshipIdempotency, DeferredReviewIdempotency, IdempotencyCompletion,
    ListReviewsQuery, MemoryRelationshipsSummary, MemoryReviewDetail, MemoryReviewPage,
    MemoryReviewStore, PreparedReviewVersionInput, ResolveMemoryReviewCommand,
    ResolveMemoryReviewOutcome,
};
use pallavi_domain::{
    AnalysisConfidence, AnalysisEvidence, DomainError, MemoryComparisonClassification, MemoryId,
    MemoryLifecycleStatus, MemoryRecord, MemoryRelationship, MemoryRelationshipId,
    MemoryRelationshipType, MemoryReview, MemoryReviewDecision, MemoryReviewId, MemoryReviewStatus,
    OrderedMemoryPair, OutboxEvent, OutboxEventId, RecommendedReviewAction, ReviewActor,
    ReviewActorKind, ReviewAuditEventKind, ReviewDecisionEvent, TemporalRelationship,
    compute_memory_fingerprint, normalize_optional_reason,
};
use serde_json::{Value, json};
use sqlx::postgres::PgRow;
use sqlx::{PgPool, Postgres, Row, Transaction};
use uuid::Uuid;

use super::idempotency::complete_idempotency_tx;
use super::outbox::insert_outbox_event_tx;
use super::{
    fetch_memory_for_update_tx, insert_memory_tx, insert_source_tx, mark_memory_archived_tx,
    mark_memory_superseded_tx,
};

macro_rules! review_select_cols {
    () => {
        "id, pair_low_memory_id, pair_high_memory_id, target_memory_id, candidate_memory_id, \
         target_version, candidate_version, target_fingerprint, candidate_fingerprint, \
         classification, confidence, temporal_relationship, recommended_action, analysis_reason, \
         evidence, status, decision, decision_reason, actor_id, actor_kind, decided_at, \
         resulting_relationship_id, resulting_version_memory_id, archived_memory_id, version, \
         stale_reason, created_at, updated_at"
    };
}

macro_rules! relationship_select_cols {
    () => {
        "id, canonical_memory_id, duplicate_memory_id, relationship_type, source_review_id, \
         decision, explanation, actor_id, actor_kind, confirmed_at, created_at"
    };
}

macro_rules! decision_event_select_cols {
    () => {
        "id, review_id, event_kind, previous_status, new_status, decision, reason, actor_id, \
         actor_kind, target_fingerprint, candidate_fingerprint, metadata, created_at"
    };
}

/// Parameterized `SQLx` adapter implementing persistent M05.3 memory reviews, append-only audit logs,
/// and durable duplicate relationships in PostgreSQL.
#[derive(Clone)]
pub struct PgMemoryReviewStore {
    pool: PgPool,
}

impl PgMemoryReviewStore {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

/// Marks active `pending` reviews referencing `memory_id` as `stale` and writes audit log entries
/// atomically inside the caller's PostgreSQL transaction.
pub(super) async fn mark_reviews_stale_for_memory_tx(
    tx: &mut Transaction<'_, Postgres>,
    memory_id: MemoryId,
    exclude_review_id: Option<MemoryReviewId>,
    stale_reason: &str,
) -> Result<(), ApplicationError> {
    let mem_uuid = memory_id.as_uuid();
    let excl = exclude_review_id.map(|r| r.as_uuid());

    let stale_rows = sqlx::query(
        r"
        SELECT id, status, target_fingerprint, candidate_fingerprint
        FROM memory_reviews
        WHERE status = 'pending'
          AND ($2::uuid IS NULL OR id <> $2)
          AND (
              target_memory_id = $1
              OR candidate_memory_id = $1
              OR pair_low_memory_id = $1
              OR pair_high_memory_id = $1
          )
        FOR UPDATE
        ",
    )
    .bind(mem_uuid)
    .bind(excl)
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, memory_id = %memory_id, "failed locking pending reviews for stale invalidation");
        ApplicationError::Persistence("failed checking pending memory reviews".to_owned())
    })?;

    for row in stale_rows {
        let rev_id: Uuid = row
            .try_get("id")
            .map_err(|e| ApplicationError::Persistence(format!("invalid review id column: {e}")))?;
        let target_fp: String = row.try_get("target_fingerprint").map_err(|e| {
            ApplicationError::Persistence(format!("invalid target_fingerprint column: {e}"))
        })?;
        let cand_fp: String = row.try_get("candidate_fingerprint").map_err(|e| {
            ApplicationError::Persistence(format!("invalid candidate_fingerprint column: {e}"))
        })?;

        sqlx::query(
            r"
            UPDATE memory_reviews
            SET
                status = 'stale',
                stale_reason = $2,
                version = version + 1,
                updated_at = NOW()
            WHERE id = $1
            ",
        )
        .bind(rev_id)
        .bind(stale_reason)
        .execute(&mut **tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, review_id = %rev_id, "failed marking review stale");
            ApplicationError::Persistence("failed invalidating stale review".to_owned())
        })?;

        let event = ReviewDecisionEvent {
            id: Uuid::new_v4(),
            review_id: MemoryReviewId::from_uuid(rev_id),
            event_kind: ReviewAuditEventKind::Stale,
            previous_status: Some(MemoryReviewStatus::Pending),
            new_status: MemoryReviewStatus::Stale,
            decision: None,
            reason: Some(stale_reason.to_owned()),
            actor_id: "system-lifecycle-hook".to_owned(),
            actor_kind: ReviewActorKind::AgentSystem,
            target_fingerprint: target_fp,
            candidate_fingerprint: cand_fp,
            metadata: json!({ "invalidated_memory_id": mem_uuid }),
            created_at: Utc::now(),
        };
        insert_audit_event_tx(tx, &event, None).await?;
    }

    Ok(())
}

async fn insert_audit_event_tx(
    tx: &mut Transaction<'_, Postgres>,
    event: &ReviewDecisionEvent,
    actor: Option<&ReviewActor>,
) -> Result<(), ApplicationError> {
    let actor_principal_id = actor.and_then(|a| a.actor_principal_id).map(|p| p.0);
    let actor_authenticated = actor.is_some_and(|a| a.authenticated);
    sqlx::query(
        r"
        INSERT INTO memory_review_decisions (
            id, review_id, event_kind, previous_status, new_status, decision, reason,
            actor_id, actor_kind, actor_principal_id, actor_authenticated,
            target_fingerprint, candidate_fingerprint, metadata, created_at
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
        ",
    )
    .bind(event.id)
    .bind(event.review_id.as_uuid())
    .bind(event.event_kind.as_str())
    .bind(event.previous_status.map(|s| s.as_str().to_owned()))
    .bind(event.new_status.as_str())
    .bind(event.decision.map(|d| d.as_str().to_owned()))
    .bind(event.reason.as_deref())
    .bind(&event.actor_id)
    .bind(event.actor_kind.as_str())
    .bind(actor_principal_id)
    .bind(actor_authenticated)
    .bind(&event.target_fingerprint)
    .bind(&event.candidate_fingerprint)
    .bind(&event.metadata)
    .bind(event.created_at)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, review_id = %event.review_id, "failed inserting review audit event");
        ApplicationError::Persistence("failed persisting review audit event".to_owned())
    })?;
    Ok(())
}

async fn lock_ordered_pair_tx(
    tx: &mut Transaction<'_, Postgres>,
    target_id: MemoryId,
    candidate_id: MemoryId,
) -> Result<(Option<MemoryRecord>, Option<MemoryRecord>), ApplicationError> {
    let pair = OrderedMemoryPair::new(target_id, candidate_id)?;
    let low_mem = fetch_memory_for_update_tx(tx, pair.low_id).await?;
    let high_mem = fetch_memory_for_update_tx(tx, pair.high_id).await?;
    if target_id == pair.low_id {
        Ok((low_mem, high_mem))
    } else {
        Ok((high_mem, low_mem))
    }
}

async fn transition_review_stale_and_commit(
    mut tx: Transaction<'_, Postgres>,
    review: &MemoryReview,
    reason: &str,
    actor: &ReviewActor,
) -> Result<(), ApplicationError> {
    sqlx::query(
        r"
        UPDATE memory_reviews
        SET status = 'stale', stale_reason = $2, version = version + 1, updated_at = NOW()
        WHERE id = $1
        ",
    )
    .bind(review.id.as_uuid())
    .bind(reason)
    .execute(&mut *tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, review_id = %review.id, "failed updating stale review status");
        ApplicationError::Persistence("failed marking review stale".to_owned())
    })?;

    let audit = ReviewDecisionEvent {
        id: Uuid::new_v4(),
        review_id: review.id,
        event_kind: ReviewAuditEventKind::Stale,
        previous_status: Some(review.status),
        new_status: MemoryReviewStatus::Stale,
        decision: None,
        reason: Some(reason.to_owned()),
        actor_id: actor.actor_id.clone(),
        actor_kind: actor.actor_kind,
        target_fingerprint: review.target_fingerprint.clone(),
        candidate_fingerprint: review.candidate_fingerprint.clone(),
        metadata: json!({ "detected_during": "resolution" }),
        created_at: Utc::now(),
    };
    insert_audit_event_tx(&mut tx, &audit, Some(actor)).await?;
    tx.commit().await.map_err(|err| {
        tracing::error!(error = %err, review_id = %review.id, "failed committing stale review invalidation");
        ApplicationError::Persistence("failed committing stale review update".to_owned())
    })?;
    Ok(())
}

async fn validate_duplicate_link_tx(
    tx: &mut Transaction<'_, Postgres>,
    canonical_id: MemoryId,
    duplicate_id: MemoryId,
) -> Result<(), ApplicationError> {
    MemoryRelationship::validate_pair(canonical_id, duplicate_id)?;
    let pair = OrderedMemoryPair::new(canonical_id, duplicate_id)?;

    let existing = sqlx::query(
        r"
        SELECT canonical_memory_id, duplicate_memory_id
        FROM memory_relationships
        WHERE canonical_memory_id IN ($1, $2)
           OR duplicate_memory_id IN ($1, $2)
        FOR UPDATE
        ",
    )
    .bind(canonical_id.as_uuid())
    .bind(duplicate_id.as_uuid())
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, "failed checking existing duplicate relationships");
        ApplicationError::Persistence("failed validating duplicate relationship".to_owned())
    })?;

    for row in existing {
        let c_uuid: Uuid = row.try_get("canonical_memory_id").map_err(|e| {
            ApplicationError::Persistence(format!("invalid canonical_memory_id column: {e}"))
        })?;
        let d_uuid: Uuid = row.try_get("duplicate_memory_id").map_err(|e| {
            ApplicationError::Persistence(format!("invalid duplicate_memory_id column: {e}"))
        })?;
        let existing_pair =
            OrderedMemoryPair::new(MemoryId::from_uuid(c_uuid), MemoryId::from_uuid(d_uuid))?;
        if existing_pair == pair {
            return Err(ApplicationError::from(DomainError::Conflict(
                "duplicate relationship already exists for this memory pair".to_owned(),
            )));
        }
        if d_uuid == duplicate_id.as_uuid() {
            return Err(ApplicationError::from(DomainError::Conflict(format!(
                "memory {duplicate_id} is already linked as a duplicate of {c_uuid}"
            ))));
        }
        if c_uuid == duplicate_id.as_uuid() {
            return Err(ApplicationError::from(DomainError::Conflict(format!(
                "contradictory canonical assignment or cycle: memory {duplicate_id} is already canonical for {d_uuid}"
            ))));
        }
    }

    // Traverse upward canonical links from canonical_id to prevent multi-hop cycles (A -> B -> C -> A).
    let mut cursor = canonical_id.as_uuid();
    let mut visited = HashSet::new();
    for _ in 0..64 {
        if !visited.insert(cursor) {
            return Err(ApplicationError::from(DomainError::Conflict(
                "duplicate relationship graph contains a cycle".to_owned(),
            )));
        }
        let parent: Option<Uuid> = sqlx::query_scalar(
            "SELECT canonical_memory_id FROM memory_relationships WHERE duplicate_memory_id = $1",
        )
        .bind(cursor)
        .fetch_optional(&mut **tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed traversing duplicate relationship graph");
            ApplicationError::Persistence("failed checking duplicate cycles".to_owned())
        })?;
        let Some(next_canonical) = parent else {
            break;
        };
        if next_canonical == duplicate_id.as_uuid() {
            return Err(ApplicationError::from(DomainError::Conflict(
                "duplicate relationship would introduce a cycle".to_owned(),
            )));
        }
        cursor = next_canonical;
    }

    Ok(())
}

async fn insert_relationship_tx(
    tx: &mut Transaction<'_, Postgres>,
    canonical_id: MemoryId,
    duplicate_id: MemoryId,
    source_review_id: Option<MemoryReviewId>,
    decision: MemoryReviewDecision,
    explanation: Option<&str>,
    actor: &ReviewActor,
) -> Result<MemoryRelationship, ApplicationError> {
    let now = Utc::now();
    let rel = MemoryRelationship {
        id: MemoryRelationshipId::new(),
        canonical_memory_id: canonical_id,
        duplicate_memory_id: duplicate_id,
        relationship_type: MemoryRelationshipType::Duplicate,
        source_review_id,
        decision,
        explanation: explanation.map(str::to_owned),
        actor_id: actor.actor_id.clone(),
        actor_kind: actor.actor_kind,
        confirmed_at: now,
        created_at: now,
    };

    sqlx::query(
        r"
        INSERT INTO memory_relationships (
            id, canonical_memory_id, duplicate_memory_id, relationship_type, source_review_id,
            decision, explanation, actor_id, actor_kind, actor_principal_id, actor_authenticated,
            confirmed_at, created_at
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
        ",
    )
    .bind(rel.id.as_uuid())
    .bind(rel.canonical_memory_id.as_uuid())
    .bind(rel.duplicate_memory_id.as_uuid())
    .bind(rel.relationship_type.as_str())
    .bind(rel.source_review_id.map(|r| r.as_uuid()))
    .bind(rel.decision.as_str())
    .bind(rel.explanation.as_deref())
    .bind(&rel.actor_id)
    .bind(rel.actor_kind.as_str())
    .bind(actor.actor_principal_id.map(|p| p.0))
    .bind(actor.authenticated)
    .bind(rel.confirmed_at)
    .bind(rel.created_at)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        if let sqlx::Error::Database(db_err) = &err
            && db_err.code().as_deref() == Some("23505")
        {
            return ApplicationError::from(DomainError::Conflict(
                "duplicate relationship already exists for this memory pair".to_owned(),
            ));
        }
        tracing::error!(error = %err, "failed persisting duplicate relationship");
        ApplicationError::Persistence("failed persisting duplicate relationship".to_owned())
    })?;

    Ok(rel)
}

async fn validate_archive_survivor_tx(
    tx: &mut Transaction<'_, Postgres>,
    candidate: &MemoryRecord,
    canonical: &MemoryRecord,
) -> Result<(), ApplicationError> {
    if candidate.id == canonical.id {
        return Err(ApplicationError::from(DomainError::Conflict(
            "cannot archive the canonical memory as redundant".to_owned(),
        )));
    }
    if candidate.lifecycle_status == MemoryLifecycleStatus::Superseded {
        return Err(ApplicationError::from(DomainError::Conflict(
            "cannot archive a superseded historical memory version".to_owned(),
        )));
    }
    if !canonical.is_active() {
        return Err(ApplicationError::from(DomainError::Conflict(format!(
            "cannot archive memory {}: canonical memory {} is '{}' rather than active",
            candidate.id,
            canonical.id,
            canonical.lifecycle_status.as_str()
        ))));
    }
    let dependent_active: bool = sqlx::query_scalar(
        r"
        SELECT EXISTS (
            SELECT 1
            FROM memory_relationships r
            JOIN memories m ON m.id = r.duplicate_memory_id
            WHERE r.canonical_memory_id = $1
              AND m.lifecycle_status = 'active'
        )
        ",
    )
    .bind(candidate.id.as_uuid())
    .fetch_one(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, memory_id = %candidate.id, "failed verifying dependent duplicates");
        ApplicationError::Persistence("failed verifying canonical dependency constraints".to_owned())
    })?;
    if dependent_active {
        return Err(ApplicationError::from(DomainError::Conflict(format!(
            "cannot archive memory {} while active duplicates still rely on it as canonical",
            candidate.id
        ))));
    }
    Ok(())
}

async fn fetch_review_for_update_tx(
    tx: &mut Transaction<'_, Postgres>,
    review_id: MemoryReviewId,
) -> Result<Option<MemoryReview>, ApplicationError> {
    let row = sqlx::query(concat!(
        "SELECT ",
        review_select_cols!(),
        " FROM memory_reviews WHERE id = $1 FOR UPDATE"
    ))
    .bind(review_id.as_uuid())
    .fetch_optional(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, review_id = %review_id, "failed locking review row");
        ApplicationError::Persistence("failed locking memory review".to_owned())
    })?;
    row.as_ref().map(map_review_row).transpose()
}

async fn list_audit_events_tx(
    tx: &mut Transaction<'_, Postgres>,
    review_id: MemoryReviewId,
) -> Result<Vec<ReviewDecisionEvent>, ApplicationError> {
    let rows = sqlx::query(concat!(
        "SELECT ",
        decision_event_select_cols!(),
        " FROM memory_review_decisions WHERE review_id = $1 ORDER BY created_at ASC, id ASC"
    ))
    .bind(review_id.as_uuid())
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, review_id = %review_id, "failed loading review audit history");
        ApplicationError::Persistence("failed loading review decision history".to_owned())
    })?;
    rows.iter().map(map_decision_event_row).collect()
}

async fn mark_changed_pair_reviews_stale_tx(
    tx: &mut Transaction<'_, Postgres>,
    pair: OrderedMemoryPair,
    target_id: MemoryId,
    live_target_fp: &str,
    live_candidate_fp: &str,
    actor: &ReviewActor,
) -> Result<(), ApplicationError> {
    let rows = sqlx::query(
        r"
        SELECT id, status, target_memory_id, target_fingerprint, candidate_fingerprint
        FROM memory_reviews
        WHERE pair_low_memory_id = $1
          AND pair_high_memory_id = $2
          AND status IN ('pending', 'dismissed')
        FOR UPDATE
        ",
    )
    .bind(pair.low_id.as_uuid())
    .bind(pair.high_id.as_uuid())
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, "failed inspecting prior reviews for pair");
        ApplicationError::Persistence("failed checking prior pair reviews".to_owned())
    })?;

    for row in rows {
        let rev_id: Uuid = row
            .try_get("id")
            .map_err(|e| ApplicationError::Persistence(format!("invalid id: {e}")))?;
        let status_raw: String = row
            .try_get("status")
            .map_err(|e| ApplicationError::Persistence(format!("invalid status: {e}")))?;
        let row_target_id: Option<Uuid> = row
            .try_get("target_memory_id")
            .map_err(|e| ApplicationError::Persistence(format!("invalid target_memory_id: {e}")))?;
        let stored_target_fp: String = row.try_get("target_fingerprint").map_err(|e| {
            ApplicationError::Persistence(format!("invalid target_fingerprint: {e}"))
        })?;
        let stored_candidate_fp: String = row.try_get("candidate_fingerprint").map_err(|e| {
            ApplicationError::Persistence(format!("invalid candidate_fingerprint: {e}"))
        })?;

        let matches_same_direction = row_target_id == Some(target_id.as_uuid())
            && stored_target_fp == live_target_fp
            && stored_candidate_fp == live_candidate_fp;
        let matches_flipped = row_target_id != Some(target_id.as_uuid())
            && stored_target_fp == live_candidate_fp
            && stored_candidate_fp == live_target_fp;
        if matches_same_direction || matches_flipped {
            continue;
        }

        let prev_status = MemoryReviewStatus::from_str(&status_raw)?;
        sqlx::query(
            "UPDATE memory_reviews SET status = 'stale', stale_reason = 'underlying memory fingerprint changed', version = version + 1, updated_at = NOW() WHERE id = $1",
        )
        .bind(rev_id)
        .execute(&mut **tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, review_id = %rev_id, "failed invalidating outdated pair review");
            ApplicationError::Persistence("failed marking outdated review stale".to_owned())
        })?;

        insert_audit_event_tx(
            tx,
            &ReviewDecisionEvent {
                id: Uuid::new_v4(),
                review_id: MemoryReviewId::from_uuid(rev_id),
                event_kind: ReviewAuditEventKind::Stale,
                previous_status: Some(prev_status),
                new_status: MemoryReviewStatus::Stale,
                decision: None,
                reason: Some("underlying memory fingerprint changed".to_owned()),
                actor_id: actor.actor_id.clone(),
                actor_kind: actor.actor_kind,
                target_fingerprint: stored_target_fp,
                candidate_fingerprint: stored_candidate_fp,
                metadata: json!({ "reopened_by": "fingerprint_change" }),
                created_at: Utc::now(),
            },
            Some(actor),
        )
        .await?;
    }
    Ok(())
}

async fn find_unchanged_pair_review_tx(
    tx: &mut Transaction<'_, Postgres>,
    pair: OrderedMemoryPair,
    target_id: MemoryId,
    live_target_fp: &str,
    live_cand_fp: &str,
    status_wanted: MemoryReviewStatus,
) -> Result<Option<MemoryReview>, ApplicationError> {
    let rows = sqlx::query(concat!(
        "SELECT ",
        review_select_cols!(),
        " FROM memory_reviews \
         WHERE pair_low_memory_id = $1 AND pair_high_memory_id = $2 AND status = $3 \
         ORDER BY created_at DESC"
    ))
    .bind(pair.low_id.as_uuid())
    .bind(pair.high_id.as_uuid())
    .bind(status_wanted.as_str())
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, "failed querying existing pair review");
        ApplicationError::Persistence("failed checking existing memory reviews".to_owned())
    })?;

    for row in rows {
        let rev = map_review_row(&row)?;
        let same_dir = rev.target_memory_id == Some(target_id)
            && rev.target_fingerprint == live_target_fp
            && rev.candidate_fingerprint == live_cand_fp;
        let flipped_dir = rev.target_memory_id != Some(target_id)
            && rev.target_fingerprint == live_cand_fp
            && rev.candidate_fingerprint == live_target_fp;
        if same_dir || flipped_dir {
            return Ok(Some(rev));
        }
    }
    Ok(None)
}

#[async_trait]
impl MemoryReviewStore for PgMemoryReviewStore {
    async fn create_or_get_review(
        &self,
        cmd: CreateMemoryReviewCommand,
    ) -> Result<CreateMemoryReviewOutcome, ApplicationError> {
        let pair = OrderedMemoryPair::new(cmd.target_memory_id, cmd.candidate_memory_id)?;
        let reason = validate_reason_required(&cmd.analysis_reason)?;
        let mut tx = begin_tx(&self.pool, "create review").await?;

        let (target_opt, cand_opt) =
            lock_ordered_pair_tx(&mut tx, cmd.target_memory_id, cmd.candidate_memory_id).await?;
        let target = target_opt.ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: cmd.target_memory_id.to_string(),
            })
        })?;
        let candidate = cand_opt.ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: cmd.candidate_memory_id.to_string(),
            })
        })?;

        let live_target_fp = compute_memory_fingerprint(&target);
        let live_candidate_fp = compute_memory_fingerprint(&candidate);

        mark_changed_pair_reviews_stale_tx(
            &mut tx,
            pair,
            target.id,
            &live_target_fp,
            &live_candidate_fp,
            &cmd.actor,
        )
        .await?;

        if let Some(existing_pending) = find_unchanged_pair_review_tx(
            &mut tx,
            pair,
            target.id,
            &live_target_fp,
            &live_candidate_fp,
            MemoryReviewStatus::Pending,
        )
        .await?
        {
            tx.commit().await.map_err(|err| {
                tracing::error!(error = %err, "failed committing existing-pending check");
                ApplicationError::Persistence("failed committing review lookup".to_owned())
            })?;
            return Ok(CreateMemoryReviewOutcome {
                disposition: CreateMemoryReviewDisposition::ExistingPending,
                review: existing_pending,
            });
        }

        if !cmd.force_reopen
            && let Some(dismissed) = find_unchanged_pair_review_tx(
                &mut tx,
                pair,
                target.id,
                &live_target_fp,
                &live_candidate_fp,
                MemoryReviewStatus::Dismissed,
            )
            .await?
        {
            tx.commit().await.map_err(|err| {
                tracing::error!(error = %err, "failed committing dismissed-suppression check");
                ApplicationError::Persistence("failed committing review lookup".to_owned())
            })?;
            return Ok(CreateMemoryReviewOutcome {
                disposition: CreateMemoryReviewDisposition::SuppressedByDismissal,
                review: dismissed,
            });
        }

        let review = insert_new_review_tx(
            &mut tx,
            pair,
            &target,
            &candidate,
            &live_target_fp,
            &live_candidate_fp,
            &cmd,
            &reason,
        )
        .await?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, review_id = %review.id, "failed committing new review");
            ApplicationError::Persistence("failed committing memory review".to_owned())
        })?;

        Ok(CreateMemoryReviewOutcome {
            disposition: CreateMemoryReviewDisposition::Created,
            review,
        })
    }

    async fn list_reviews(
        &self,
        query: ListReviewsQuery,
    ) -> Result<MemoryReviewPage, ApplicationError> {
        let clamped_limit = query.limit.clamp(1, 100);
        let status_filter = query.status.map(|s| s.as_str().to_owned());
        let mem_filter = query.memory_id.map(|m| m.as_uuid());
        let class_filter = query.classification.map(|c| c.as_str().to_owned());

        let total_i64: i64 = sqlx::query_scalar(
            r"
            SELECT COUNT(*)
            FROM memory_reviews
            WHERE ($1::varchar IS NULL OR status = $1)
              AND ($2::uuid IS NULL OR target_memory_id = $2 OR candidate_memory_id = $2 OR pair_low_memory_id = $2 OR pair_high_memory_id = $2)
              AND ($3::varchar IS NULL OR classification = $3)
            ",
        )
        .bind(status_filter.as_deref())
        .bind(mem_filter)
        .bind(class_filter.as_deref())
        .fetch_one(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed counting memory reviews");
            ApplicationError::Persistence("failed listing memory reviews".to_owned())
        })?;

        let rows = sqlx::query(concat!(
            "SELECT ",
            review_select_cols!(),
            " FROM memory_reviews \
             WHERE ($1::varchar IS NULL OR status = $1) \
               AND ($2::uuid IS NULL OR target_memory_id = $2 OR candidate_memory_id = $2 OR pair_low_memory_id = $2 OR pair_high_memory_id = $2) \
               AND ($3::varchar IS NULL OR classification = $3) \
             ORDER BY created_at DESC, id DESC \
             LIMIT $4 OFFSET $5"
        ))
        .bind(status_filter.as_deref())
        .bind(mem_filter)
        .bind(class_filter.as_deref())
        .bind(i64::from(clamped_limit))
        .bind(i64::from(query.offset))
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed querying memory reviews");
            ApplicationError::Persistence("failed listing memory reviews".to_owned())
        })?;

        let items = rows
            .iter()
            .map(map_review_row)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(MemoryReviewPage {
            items,
            total: u64::try_from(total_i64).unwrap_or(0),
            limit: clamped_limit,
            offset: query.offset,
        })
    }

    async fn get_review_with_history(
        &self,
        review_id: MemoryReviewId,
    ) -> Result<Option<MemoryReviewDetail>, ApplicationError> {
        let row = sqlx::query(concat!(
            "SELECT ",
            review_select_cols!(),
            " FROM memory_reviews WHERE id = $1"
        ))
        .bind(review_id.as_uuid())
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, review_id = %review_id, "failed reading memory review");
            ApplicationError::Persistence("failed fetching memory review".to_owned())
        })?;
        let Some(row) = row else {
            return Ok(None);
        };
        let review = map_review_row(&row)?;

        let events = sqlx::query(concat!(
            "SELECT ",
            decision_event_select_cols!(),
            " FROM memory_review_decisions WHERE review_id = $1 ORDER BY created_at ASC, id ASC"
        ))
        .bind(review_id.as_uuid())
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, review_id = %review_id, "failed reading decision history");
            ApplicationError::Persistence("failed fetching review history".to_owned())
        })?;
        let decision_history = events
            .iter()
            .map(map_decision_event_row)
            .collect::<Result<Vec<_>, _>>()?;

        let (live_target_fp_opt, live_candidate_fp_opt) =
            load_live_fingerprints(&self.pool, &review).await?;
        let currently_stale = review.status == MemoryReviewStatus::Stale
            || live_target_fp_opt.as_deref() != Some(review.target_fingerprint.as_str())
            || live_candidate_fp_opt.as_deref() != Some(review.candidate_fingerprint.as_str());

        Ok(Some(MemoryReviewDetail {
            review,
            currently_stale,
            current_target_fingerprint: live_target_fp_opt,
            current_candidate_fingerprint: live_candidate_fp_opt,
            decision_history,
        }))
    }

    async fn resolve_review(
        &self,
        cmd: ResolveMemoryReviewCommand,
        prepared_version: Option<PreparedReviewVersionInput>,
        idempotency: Option<DeferredReviewIdempotency>,
    ) -> Result<ResolveMemoryReviewOutcome, ApplicationError> {
        let clean_reason = normalize_optional_reason("reason", cmd.reason.as_deref())?;
        let mut tx = begin_tx(&self.pool, "resolve review").await?;

        let review = fetch_review_for_update_tx(&mut tx, cmd.review_id)
            .await?
            .ok_or_else(|| {
                ApplicationError::from(DomainError::NotFound {
                    entity: "memory_review",
                    id: cmd.review_id.to_string(),
                })
            })?;

        validate_review_resolution_eligibility(&review, &cmd)?;

        let (Some(target_id), Some(cand_id)) =
            (review.target_memory_id, review.candidate_memory_id)
        else {
            transition_review_stale_and_commit(
                tx,
                &review,
                "one or both underlying memories were deleted",
                &cmd.actor,
            )
            .await?;
            return Err(ApplicationError::from(DomainError::Conflict(
                "review became stale because a referenced memory was deleted".to_owned(),
            )));
        };

        let (target_opt, cand_opt) = lock_ordered_pair_tx(&mut tx, target_id, cand_id).await?;
        let (Some(target_mem), Some(cand_mem)) = (target_opt, cand_opt) else {
            transition_review_stale_and_commit(
                tx,
                &review,
                "one or both underlying memories were deleted",
                &cmd.actor,
            )
            .await?;
            return Err(ApplicationError::from(DomainError::Conflict(
                "review became stale because a referenced memory was deleted".to_owned(),
            )));
        };

        let live_target_fp = compute_memory_fingerprint(&target_mem);
        let live_candidate_fp = compute_memory_fingerprint(&cand_mem);
        if live_target_fp != review.target_fingerprint
            || live_candidate_fp != review.candidate_fingerprint
        {
            transition_review_stale_and_commit(
                tx,
                &review,
                "underlying memory content, version, or lifecycle state changed",
                &cmd.actor,
            )
            .await?;
            return Err(ApplicationError::from(DomainError::Conflict(
                "review became stale because one or both underlying memories changed".to_owned(),
            )));
        }

        let outcome = apply_review_decision_tx(
            &mut tx,
            review,
            target_mem,
            cand_mem,
            cmd,
            clean_reason,
            prepared_version,
        )
        .await?;

        if let Some(def) = idempotency {
            let body = (def.format_body)(&outcome)?;
            complete_idempotency_tx(
                &mut tx,
                &IdempotencyCompletion {
                    lease: def.lease,
                    status_code: def.status_code,
                    response_body: body,
                },
            )
            .await?;
        }

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing review resolution");
            ApplicationError::Persistence("failed committing review decision".to_owned())
        })?;

        Ok(outcome)
    }

    async fn create_duplicate_relationship(
        &self,
        cmd: CreateDuplicateRelationshipCommand,
        idempotency: Option<DeferredRelationshipIdempotency>,
    ) -> Result<MemoryRelationship, ApplicationError> {
        let explanation = normalize_optional_reason("explanation", cmd.explanation.as_deref())?;
        let mut tx = begin_tx(&self.pool, "create duplicate relationship").await?;

        let (canon_opt, dup_opt) =
            lock_ordered_pair_tx(&mut tx, cmd.canonical_memory_id, cmd.duplicate_memory_id).await?;
        let canon = canon_opt.ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: cmd.canonical_memory_id.to_string(),
            })
        })?;
        let dup = dup_opt.ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: cmd.duplicate_memory_id.to_string(),
            })
        })?;
        if !canon.is_active() || !dup.is_active() {
            tx.rollback().await.ok();
            return Err(ApplicationError::from(DomainError::Conflict(
                "both canonical and duplicate memories must be active to confirm duplication"
                    .to_owned(),
            )));
        }

        validate_duplicate_link_tx(&mut tx, canon.id, dup.id).await?;
        let rel = insert_relationship_tx(
            &mut tx,
            canon.id,
            dup.id,
            cmd.source_review_id,
            MemoryReviewDecision::ConfirmedDuplicate,
            explanation.as_deref(),
            &cmd.actor,
        )
        .await?;

        if let Some(review_id) = cmd.source_review_id {
            resolve_linked_review_for_relationship_tx(
                &mut tx, review_id, &canon, &dup, &rel, &cmd.actor,
            )
            .await?;
        }

        if let Some(def) = idempotency {
            let body = (def.format_body)(&rel)?;
            complete_idempotency_tx(
                &mut tx,
                &IdempotencyCompletion {
                    lease: def.lease,
                    status_code: def.status_code,
                    response_body: body,
                },
            )
            .await?;
        }

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing duplicate relationship");
            ApplicationError::Persistence("failed committing duplicate relationship".to_owned())
        })?;
        Ok(rel)
    }

    async fn archive_duplicate_relationship(
        &self,
        cmd: ArchiveDuplicateRelationshipCommand,
        idempotency: Option<DeferredArchiveDuplicateIdempotency>,
    ) -> Result<ArchiveDuplicateRelationshipOutcome, ApplicationError> {
        let mut tx = begin_tx(&self.pool, "archive duplicate relationship").await?;
        let (outcome, _fps) = execute_archive_duplicate_tx(&mut tx, cmd, idempotency).await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing duplicate archive transaction");
            ApplicationError::Persistence("failed committing duplicate archive".to_owned())
        })?;
        Ok(outcome)
    }

    async fn list_relationships_for_memory(
        &self,
        memory_id: MemoryId,
    ) -> Result<MemoryRelationshipsSummary, ApplicationError> {
        let exists: bool = sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM memories WHERE id = $1)")
            .bind(memory_id.as_uuid())
            .fetch_one(&self.pool)
            .await
            .map_err(|err| {
                tracing::error!(error = %err, memory_id = %memory_id, "failed verifying memory existence");
                ApplicationError::Persistence("failed checking memory existence".to_owned())
            })?;
        if !exists {
            return Err(ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: memory_id.to_string(),
            }));
        }

        let rel_rows = sqlx::query(concat!(
            "SELECT ",
            relationship_select_cols!(),
            " FROM memory_relationships \
             WHERE canonical_memory_id = $1 OR duplicate_memory_id = $1 \
             ORDER BY confirmed_at DESC, id DESC"
        ))
        .bind(memory_id.as_uuid())
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, memory_id = %memory_id, "failed querying duplicate relationships");
            ApplicationError::Persistence("failed listing duplicate relationships".to_owned())
        })?;
        let duplicate_relationships = rel_rows
            .iter()
            .map(map_relationship_row)
            .collect::<Result<Vec<_>, _>>()?;

        let page = self
            .list_reviews(ListReviewsQuery {
                status: None,
                memory_id: Some(memory_id),
                classification: None,
                limit: 50,
                offset: 0,
            })
            .await?;

        Ok(MemoryRelationshipsSummary {
            memory_id,
            duplicate_relationships,
            reviews: page.items,
        })
    }

    async fn get_relationship(
        &self,
        relationship_id: MemoryRelationshipId,
    ) -> Result<Option<MemoryRelationship>, ApplicationError> {
        let row = sqlx::query(concat!(
            "SELECT ",
            relationship_select_cols!(),
            " FROM memory_relationships WHERE id = $1"
        ))
        .bind(relationship_id.as_uuid())
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, relationship_id = %relationship_id, "failed reading duplicate relationship");
            ApplicationError::Persistence("failed reading duplicate relationship".to_owned())
        })?;
        row.as_ref().map(map_relationship_row).transpose()
    }

    async fn list_rescan_memory_ids(
        &self,
        target_memory_id: Option<MemoryId>,
        limit: u32,
    ) -> Result<Vec<MemoryId>, ApplicationError> {
        if let Some(id) = target_memory_id {
            return Ok(vec![id]);
        }
        let rows: Vec<Uuid> = sqlx::query_scalar(
            r"
            SELECT DISTINCT m.id
            FROM memory_reviews r
            JOIN memories m ON m.id IN (r.target_memory_id, r.candidate_memory_id)
            WHERE r.status IN ('stale', 'pending')
              AND m.lifecycle_status = 'active'
            LIMIT $1
            ",
        )
        .bind(i64::from(limit.clamp(1, 20)))
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed selecting bounded rescan targets");
            ApplicationError::Persistence("failed finding rescan targets".to_owned())
        })?;
        Ok(rows.into_iter().map(MemoryId::from_uuid).collect())
    }
}

pub(super) async fn execute_resolve_review_tx(
    tx: &mut Transaction<'_, Postgres>,
    cmd: ResolveMemoryReviewCommand,
    prepared_version: Option<PreparedReviewVersionInput>,
    idempotency: Option<DeferredReviewIdempotency>,
) -> Result<(ResolveMemoryReviewOutcome, Vec<(String, String)>), ApplicationError> {
    let clean_reason = normalize_optional_reason("reason", cmd.reason.as_deref())?;
    let review = fetch_review_for_update_tx(tx, cmd.review_id)
        .await?
        .ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory_review",
                id: cmd.review_id.to_string(),
            })
        })?;

    validate_review_resolution_eligibility(&review, &cmd)?;

    let (Some(target_id), Some(cand_id)) = (review.target_memory_id, review.candidate_memory_id)
    else {
        return Err(ApplicationError::from(DomainError::Conflict(
            "review became stale because a referenced memory was deleted".to_owned(),
        )));
    };

    let (target_opt, cand_opt) = lock_ordered_pair_tx(tx, target_id, cand_id).await?;
    let (Some(target_mem), Some(cand_mem)) = (target_opt, cand_opt) else {
        return Err(ApplicationError::from(DomainError::Conflict(
            "review became stale because a referenced memory was deleted".to_owned(),
        )));
    };

    let live_target_fp = compute_memory_fingerprint(&target_mem);
    let live_candidate_fp = compute_memory_fingerprint(&cand_mem);
    if live_target_fp != review.target_fingerprint
        || live_candidate_fp != review.candidate_fingerprint
    {
        return Err(ApplicationError::from(DomainError::Conflict(
            "review became stale because one or both underlying memories changed".to_owned(),
        )));
    }
    let fingerprints = vec![
        (target_mem.id.to_string(), live_target_fp),
        (cand_mem.id.to_string(), live_candidate_fp),
    ];

    let outcome = apply_review_decision_tx(
        tx,
        review,
        target_mem,
        cand_mem,
        cmd,
        clean_reason,
        prepared_version,
    )
    .await?;

    if let Some(def) = idempotency {
        let body = (def.format_body)(&outcome)?;
        complete_idempotency_tx(
            tx,
            &IdempotencyCompletion {
                lease: def.lease,
                status_code: def.status_code,
                response_body: body,
            },
        )
        .await?;
    }

    Ok((outcome, fingerprints))
}

pub(super) async fn execute_archive_duplicate_tx(
    tx: &mut Transaction<'_, Postgres>,
    cmd: ArchiveDuplicateRelationshipCommand,
    idempotency: Option<DeferredArchiveDuplicateIdempotency>,
) -> Result<(ArchiveDuplicateRelationshipOutcome, Vec<(String, String)>), ApplicationError> {
    let clean_reason = normalize_optional_reason("reason", cmd.reason.as_deref())?;
    let rel_row = sqlx::query(concat!(
        "SELECT ",
        relationship_select_cols!(),
        " FROM memory_relationships WHERE id = $1 FOR UPDATE"
    ))
    .bind(cmd.relationship_id.as_uuid())
    .fetch_optional(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, relationship_id = %cmd.relationship_id, "failed locking relationship");
        ApplicationError::Persistence("failed locking duplicate relationship".to_owned())
    })?
    .ok_or_else(|| {
        ApplicationError::from(DomainError::NotFound {
            entity: "memory_relationship",
            id: cmd.relationship_id.to_string(),
        })
    })?;
    let rel = map_relationship_row(&rel_row)?;

    let (canon_opt, dup_opt) =
        lock_ordered_pair_tx(tx, rel.canonical_memory_id, rel.duplicate_memory_id).await?;
    let canon = canon_opt.ok_or_else(|| {
        ApplicationError::from(DomainError::Conflict(
            "canonical memory no longer exists; cannot safely archive duplicate".to_owned(),
        ))
    })?;
    let mut dup = dup_opt.ok_or_else(|| {
        ApplicationError::from(DomainError::NotFound {
            entity: "memory",
            id: rel.duplicate_memory_id.to_string(),
        })
    })?;
    let fingerprints = vec![
        (canon.id.to_string(), compute_memory_fingerprint(&canon)),
        (dup.id.to_string(), compute_memory_fingerprint(&dup)),
    ];

    let (already_archived, outbox_event_id) =
        if dup.lifecycle_status == MemoryLifecycleStatus::Archived {
            (true, None)
        } else {
            validate_archive_survivor_tx(tx, &dup, &canon).await?;
            dup.archive()?;
            mark_memory_archived_tx(tx, &dup).await?;
            let ev = OutboxEvent::memory_archived(dup.id, dup.source_id);
            insert_outbox_event_tx(tx, &ev).await?;
            mark_reviews_stale_for_memory_tx(
                tx,
                dup.id,
                rel.source_review_id,
                "redundant duplicate memory was explicitly archived",
            )
            .await?;
            (false, Some(ev.id))
        };

    let updated_review = if let Some(review_id) = rel.source_review_id {
        record_archive_on_review_tx(tx, review_id, &dup, clean_reason.as_deref(), &cmd.actor)
            .await?
    } else {
        None
    };

    let outcome = ArchiveDuplicateRelationshipOutcome {
        relationship: rel,
        canonical_memory: canon,
        archived_memory: dup,
        already_archived,
        outbox_event_id,
        updated_review,
    };

    if let Some(def) = idempotency {
        let body = (def.format_body)(&outcome)?;
        complete_idempotency_tx(
            tx,
            &IdempotencyCompletion {
                lease: def.lease,
                status_code: def.status_code,
                response_body: body,
            },
        )
        .await?;
    }

    Ok((outcome, fingerprints))
}

async fn begin_tx<'a>(
    pool: &'a PgPool,
    label: &'static str,
) -> Result<Transaction<'a, Postgres>, ApplicationError> {
    pool.begin().await.map_err(|err| {
        tracing::error!(error = %err, operation = label, "failed starting database transaction");
        ApplicationError::Persistence("failed starting database transaction".to_owned())
    })
}

fn validate_reason_required(raw: &str) -> Result<String, ApplicationError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApplicationError::from(DomainError::Validation(
            "analysis_reason cannot be empty".to_owned(),
        )));
    }
    Ok(trimmed.to_owned())
}

#[allow(clippy::too_many_arguments)]
async fn insert_new_review_tx(
    tx: &mut Transaction<'_, Postgres>,
    pair: OrderedMemoryPair,
    target: &MemoryRecord,
    candidate: &MemoryRecord,
    live_target_fp: &str,
    live_candidate_fp: &str,
    cmd: &CreateMemoryReviewCommand,
    reason: &str,
) -> Result<MemoryReview, ApplicationError> {
    let now = Utc::now();
    let evidence_json = serde_json::to_value(&cmd.evidence).map_err(|_| {
        ApplicationError::Configuration("failed serializing review evidence".to_owned())
    })?;
    let review = MemoryReview {
        id: MemoryReviewId::new(),
        pair_low_memory_id: Some(pair.low_id),
        pair_high_memory_id: Some(pair.high_id),
        target_memory_id: Some(target.id),
        candidate_memory_id: Some(candidate.id),
        target_version: target.version,
        candidate_version: candidate.version,
        target_fingerprint: live_target_fp.to_owned(),
        candidate_fingerprint: live_candidate_fp.to_owned(),
        classification: cmd.classification,
        confidence: cmd.confidence,
        temporal_relationship: cmd.temporal_relationship,
        recommended_action: cmd.recommended_action,
        analysis_reason: reason.to_owned(),
        evidence: cmd.evidence.clone(),
        status: MemoryReviewStatus::Pending,
        decision: None,
        decision_reason: None,
        actor_id: None,
        actor_kind: None,
        decided_at: None,
        resulting_relationship_id: None,
        resulting_version_memory_id: None,
        archived_memory_id: None,
        version: 1,
        stale_reason: None,
        created_at: now,
        updated_at: now,
    };

    sqlx::query(
        r"
        INSERT INTO memory_reviews (
            id, pair_low_memory_id, pair_high_memory_id, target_memory_id, candidate_memory_id,
            target_version, candidate_version, target_fingerprint, candidate_fingerprint,
            classification, confidence, temporal_relationship, recommended_action, analysis_reason,
            evidence, status, version, created_at, updated_at
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, 'pending', 1, $16, $16)
        ",
    )
    .bind(review.id.as_uuid())
    .bind(pair.low_id.as_uuid())
    .bind(pair.high_id.as_uuid())
    .bind(target.id.as_uuid())
    .bind(candidate.id.as_uuid())
    .bind(review.target_version)
    .bind(review.candidate_version)
    .bind(&review.target_fingerprint)
    .bind(&review.candidate_fingerprint)
    .bind(review.classification.as_str())
    .bind(review.confidence.as_str())
    .bind(review.temporal_relationship.as_str())
    .bind(review.recommended_action.as_str())
    .bind(&review.analysis_reason)
    .bind(&evidence_json)
    .bind(now)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        if let sqlx::Error::Database(db_err) = &err
            && db_err.code().as_deref() == Some("23505")
        {
            return ApplicationError::from(DomainError::Conflict(
                "pending review already exists for this pair and memory fingerprints".to_owned(),
            ));
        }
        tracing::error!(error = %err, "failed inserting memory review");
        ApplicationError::Persistence("failed persisting memory review".to_owned())
    })?;

    insert_audit_event_tx(
        tx,
        &ReviewDecisionEvent {
            id: Uuid::new_v4(),
            review_id: review.id,
            event_kind: ReviewAuditEventKind::Created,
            previous_status: None,
            new_status: MemoryReviewStatus::Pending,
            decision: None,
            reason: Some(review.analysis_reason.clone()),
            actor_id: cmd.actor.actor_id.clone(),
            actor_kind: cmd.actor.actor_kind,
            target_fingerprint: review.target_fingerprint.clone(),
            candidate_fingerprint: review.candidate_fingerprint.clone(),
            metadata: json!({
                "classification": review.classification.as_str(),
                "force_reopen": cmd.force_reopen,
            }),
            created_at: now,
        },
        Some(&cmd.actor),
    )
    .await?;

    Ok(review)
}

fn validate_review_resolution_eligibility(
    review: &MemoryReview,
    cmd: &ResolveMemoryReviewCommand,
) -> Result<(), ApplicationError> {
    if let Some(expected) = cmd.expected_version
        && expected != review.version
    {
        return Err(ApplicationError::from(DomainError::Conflict(format!(
            "review {} version mismatch: expected {expected}, current is {}",
            review.id, review.version
        ))));
    }

    match review.status {
        MemoryReviewStatus::Stale => Err(ApplicationError::from(DomainError::Conflict(
            "review is stale; run analysis or rescan on updated memories".to_owned(),
        ))),
        MemoryReviewStatus::Dismissed => Err(ApplicationError::from(DomainError::Conflict(
            "review was already dismissed; analyze updated memories to reopen".to_owned(),
        ))),
        MemoryReviewStatus::Resolved => {
            if cmd.decision == MemoryReviewDecision::ArchiveRedundantMemory
                && review.decision == Some(MemoryReviewDecision::ConfirmedDuplicate)
                && review.archived_memory_id.is_none()
            {
                Ok(())
            } else {
                Err(ApplicationError::from(DomainError::Conflict(
                    "review is already resolved and cannot accept a conflicting decision"
                        .to_owned(),
                )))
            }
        }
        MemoryReviewStatus::Confirmed => match cmd.decision {
            MemoryReviewDecision::ConfirmedDuplicate
            | MemoryReviewDecision::ArchiveRedundantMemory
            | MemoryReviewDecision::CreateNewVersion => Ok(()),
            _ => Err(ApplicationError::from(DomainError::Conflict(format!(
                "confirmed review cannot transition to '{}'",
                cmd.decision.as_str()
            )))),
        },
        MemoryReviewStatus::Pending => Ok(()),
    }
}

#[allow(clippy::too_many_arguments)]
async fn apply_review_decision_tx(
    tx: &mut Transaction<'_, Postgres>,
    mut review: MemoryReview,
    target_mem: MemoryRecord,
    cand_mem: MemoryRecord,
    cmd: ResolveMemoryReviewCommand,
    clean_reason: Option<String>,
    prepared_version: Option<PreparedReviewVersionInput>,
) -> Result<ResolveMemoryReviewOutcome, ApplicationError> {
    let prev_status = review.status;
    let now = Utc::now();
    let mut relationship = None;
    let mut superseded_memory = None;
    let mut new_version_memory = None;
    let mut archived_memory = None;
    let mut outbox_event_ids: Vec<OutboxEventId> = Vec::new();
    let audit_kind: ReviewAuditEventKind;

    match cmd.decision {
        MemoryReviewDecision::ConfirmedDuplicate => {
            let (canon, dup) =
                select_canonical_and_duplicate(&target_mem, &cand_mem, cmd.canonical_memory_id)?;
            validate_duplicate_link_tx(tx, canon.id, dup.id).await?;
            let rel = insert_relationship_tx(
                tx,
                canon.id,
                dup.id,
                Some(review.id),
                MemoryReviewDecision::ConfirmedDuplicate,
                clean_reason.as_deref(),
                &cmd.actor,
            )
            .await?;
            review.resulting_relationship_id = Some(rel.id);
            relationship = Some(rel);
            audit_kind = ReviewAuditEventKind::Resolved;
        }
        MemoryReviewDecision::Dismissed => audit_kind = ReviewAuditEventKind::Dismissed,
        MemoryReviewDecision::PreserveBoth
        | MemoryReviewDecision::PotentialConflictConfirmed
        | MemoryReviewDecision::HistoricalChangeConfirmed => {
            audit_kind = ReviewAuditEventKind::Confirmed;
        }
        MemoryReviewDecision::CreateNewVersion => {
            let (old_rec, new_ver) = apply_create_version_decision_tx(
                tx,
                &mut review,
                target_mem,
                cand_mem,
                prepared_version,
                &mut outbox_event_ids,
            )
            .await?;
            superseded_memory = Some(old_rec);
            new_version_memory = Some(new_ver);
            audit_kind = ReviewAuditEventKind::VersionCreated;
        }
        MemoryReviewDecision::ArchiveRedundantMemory => {
            let (rel, archived) = apply_archive_decision_tx(
                tx,
                &mut review,
                target_mem,
                cand_mem,
                cmd.archive_memory_id,
                &mut outbox_event_ids,
            )
            .await?;
            relationship = Some(rel);
            archived_memory = Some(archived);
            audit_kind = ReviewAuditEventKind::Archived;
        }
    }

    persist_review_update_and_audit_tx(
        tx,
        &mut review,
        prev_status,
        cmd.decision,
        clean_reason,
        &cmd.actor,
        audit_kind,
        &outbox_event_ids,
        now,
    )
    .await?;

    let history = list_audit_events_tx(tx, review.id).await?;
    Ok(ResolveMemoryReviewOutcome {
        review,
        relationship,
        superseded_memory,
        new_version_memory,
        archived_memory,
        outbox_event_ids,
        decision_history: history,
    })
}

async fn apply_create_version_decision_tx(
    tx: &mut Transaction<'_, Postgres>,
    review: &mut MemoryReview,
    target_mem: MemoryRecord,
    cand_mem: MemoryRecord,
    prepared_version: Option<PreparedReviewVersionInput>,
    outbox_event_ids: &mut Vec<OutboxEventId>,
) -> Result<(MemoryRecord, MemoryRecord), ApplicationError> {
    let prepared = prepared_version.ok_or_else(|| {
        ApplicationError::from(DomainError::Validation(
            "version_update is required for create_new_version".to_owned(),
        ))
    })?;
    let mut old_rec = if prepared.supersede_memory_id == target_mem.id {
        target_mem
    } else {
        cand_mem
    };
    if !old_rec.is_active() {
        return Err(ApplicationError::from(DomainError::Conflict(format!(
            "memory {} is in '{}' state and cannot be superseded",
            old_rec.id,
            old_rec.lifecycle_status.as_str()
        ))));
    }
    let new_ver = old_rec.supersede_with_new_version(prepared.version_input)?;
    insert_source_tx(tx, &prepared.new_source).await?;
    insert_memory_tx(tx, &new_ver).await?;
    mark_memory_superseded_tx(tx, &old_rec, new_ver.id).await?;
    let sup_ev = OutboxEvent::memory_superseded(
        old_rec.id,
        old_rec.source_id,
        new_ver.id,
        old_rec.supersession_reason.as_deref(),
    );
    let cr_ev = OutboxEvent::memory_created(&new_ver);
    insert_outbox_event_tx(tx, &sup_ev).await?;
    insert_outbox_event_tx(tx, &cr_ev).await?;
    outbox_event_ids.extend([sup_ev.id, cr_ev.id]);
    mark_reviews_stale_for_memory_tx(
        tx,
        old_rec.id,
        Some(review.id),
        "memory superseded during review version resolution",
    )
    .await?;
    review.resulting_version_memory_id = Some(new_ver.id);
    Ok((old_rec, new_ver))
}

async fn apply_archive_decision_tx(
    tx: &mut Transaction<'_, Postgres>,
    review: &mut MemoryReview,
    target_mem: MemoryRecord,
    cand_mem: MemoryRecord,
    archive_memory_id: Option<MemoryId>,
    outbox_event_ids: &mut Vec<OutboxEventId>,
) -> Result<(MemoryRelationship, MemoryRecord), ApplicationError> {
    let archive_id = archive_memory_id.ok_or_else(|| {
        ApplicationError::from(DomainError::Validation(
            "archive_memory_id is required for archive_redundant_memory".to_owned(),
        ))
    })?;
    if archive_id != target_mem.id && archive_id != cand_mem.id {
        return Err(ApplicationError::from(DomainError::Validation(
            "archive_memory_id must reference one of the two reviewed memories".to_owned(),
        )));
    }
    let pair = OrderedMemoryPair::new(target_mem.id, cand_mem.id)?;
    let rel_row = sqlx::query(concat!(
        "SELECT ",
        relationship_select_cols!(),
        " FROM memory_relationships \
         WHERE LEAST(canonical_memory_id, duplicate_memory_id) = $1 \
           AND GREATEST(canonical_memory_id, duplicate_memory_id) = $2 FOR UPDATE"
    ))
    .bind(pair.low_id.as_uuid())
    .bind(pair.high_id.as_uuid())
    .fetch_optional(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, "failed checking duplicate relationship for archival");
        ApplicationError::Persistence("failed verifying duplicate relationship".to_owned())
    })?
    .ok_or_else(|| {
        ApplicationError::from(DomainError::Conflict(
            "explicit confirmed duplicate relationship is required before archiving redundant memory".to_owned(),
        ))
    })?;
    let rel = map_relationship_row(&rel_row)?;
    let (mut to_archive, canonical) = if archive_id == target_mem.id {
        (target_mem, cand_mem)
    } else {
        (cand_mem, target_mem)
    };
    if rel.duplicate_memory_id != to_archive.id || rel.canonical_memory_id != canonical.id {
        return Err(ApplicationError::from(DomainError::Conflict(format!(
            "only confirmed duplicate memory {} (not canonical {}) can be archived as redundant",
            rel.duplicate_memory_id, rel.canonical_memory_id
        ))));
    }
    validate_archive_survivor_tx(tx, &to_archive, &canonical).await?;
    to_archive.archive()?;
    mark_memory_archived_tx(tx, &to_archive).await?;
    let ev = OutboxEvent::memory_archived(to_archive.id, to_archive.source_id);
    insert_outbox_event_tx(tx, &ev).await?;
    outbox_event_ids.push(ev.id);
    mark_reviews_stale_for_memory_tx(
        tx,
        to_archive.id,
        Some(review.id),
        "redundant duplicate memory archived during review resolution",
    )
    .await?;
    review.archived_memory_id = Some(to_archive.id);
    review.resulting_relationship_id = Some(rel.id);
    Ok((rel, to_archive))
}

#[allow(clippy::too_many_arguments)]
async fn persist_review_update_and_audit_tx(
    tx: &mut Transaction<'_, Postgres>,
    review: &mut MemoryReview,
    prev_status: MemoryReviewStatus,
    decision: MemoryReviewDecision,
    clean_reason: Option<String>,
    actor: &ReviewActor,
    audit_kind: ReviewAuditEventKind,
    outbox_event_ids: &[OutboxEventId],
    now: chrono::DateTime<Utc>,
) -> Result<(), ApplicationError> {
    review.status = decision.target_status();
    review.decision = Some(decision);
    review.decision_reason.clone_from(&clean_reason);
    review.actor_id = Some(actor.actor_id.clone());
    review.actor_kind = Some(actor.actor_kind);
    review.decided_at = Some(now);
    review.version += 1;
    review.updated_at = now;

    sqlx::query(
        r"
        UPDATE memory_reviews
        SET
            status = $2,
            decision = $3,
            decision_reason = $4,
            actor_id = $5,
            actor_kind = $6,
            actor_principal_id = $12,
            actor_authenticated = $13,
            decided_at = $7,
            resulting_relationship_id = $8,
            resulting_version_memory_id = $9,
            archived_memory_id = $10,
            version = $11,
            updated_at = $7
        WHERE id = $1
        ",
    )
    .bind(review.id.as_uuid())
    .bind(review.status.as_str())
    .bind(review.decision.map(|d| d.as_str().to_owned()))
    .bind(review.decision_reason.as_deref())
    .bind(review.actor_id.as_deref())
    .bind(review.actor_kind.map(|k| k.as_str().to_owned()))
    .bind(review.decided_at)
    .bind(review.resulting_relationship_id.map(|r| r.as_uuid()))
    .bind(review.resulting_version_memory_id.map(|m| m.as_uuid()))
    .bind(review.archived_memory_id.map(|m| m.as_uuid()))
    .bind(review.version)
    .bind(actor.actor_principal_id.map(|p| p.0))
    .bind(actor.authenticated)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, review_id = %review.id, "failed updating resolved memory review");
        ApplicationError::Persistence("failed persisting review resolution".to_owned())
    })?;

    insert_audit_event_tx(
        tx,
        &ReviewDecisionEvent {
            id: Uuid::new_v4(),
            review_id: review.id,
            event_kind: audit_kind,
            previous_status: Some(prev_status),
            new_status: review.status,
            decision: review.decision,
            reason: clean_reason,
            actor_id: actor.actor_id.clone(),
            actor_kind: actor.actor_kind,
            target_fingerprint: review.target_fingerprint.clone(),
            candidate_fingerprint: review.candidate_fingerprint.clone(),
            metadata: json!({
                "review_version": review.version,
                "outbox_event_ids": outbox_event_ids.iter().map(OutboxEventId::as_uuid).collect::<Vec<_>>(),
            }),
            created_at: now,
        },
        Some(actor),
    )
    .await
}

fn select_canonical_and_duplicate<'a>(
    target: &'a MemoryRecord,
    candidate: &'a MemoryRecord,
    requested_canonical: Option<MemoryId>,
) -> Result<(&'a MemoryRecord, &'a MemoryRecord), ApplicationError> {
    let (canon, dup) = match requested_canonical {
        None => (target, candidate),
        Some(id) if id == target.id => (target, candidate),
        Some(id) if id == candidate.id => (candidate, target),
        Some(other) => {
            return Err(ApplicationError::from(DomainError::Validation(format!(
                "canonical_memory_id {other} must be either target {} or candidate {}",
                target.id, candidate.id
            ))));
        }
    };
    if !canon.is_active() || !dup.is_active() {
        return Err(ApplicationError::from(DomainError::Conflict(
            "canonical and duplicate memories must both be active when confirming duplication"
                .to_owned(),
        )));
    }
    Ok((canon, dup))
}

async fn resolve_linked_review_for_relationship_tx(
    tx: &mut Transaction<'_, Postgres>,
    review_id: MemoryReviewId,
    canon: &MemoryRecord,
    dup: &MemoryRecord,
    rel: &MemoryRelationship,
    actor: &ReviewActor,
) -> Result<(), ApplicationError> {
    let review = fetch_review_for_update_tx(tx, review_id)
        .await?
        .ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory_review",
                id: review_id.to_string(),
            })
        })?;
    if !review.status.is_actionable() {
        return Err(ApplicationError::from(DomainError::Conflict(format!(
            "source review {} is in '{}' state and cannot be linked",
            review_id,
            review.status.as_str()
        ))));
    }
    let expected_pair = OrderedMemoryPair::new(canon.id, dup.id)?;
    if review.pair_low_memory_id != Some(expected_pair.low_id)
        || review.pair_high_memory_id != Some(expected_pair.high_id)
    {
        return Err(ApplicationError::from(DomainError::Validation(
            "source_review_id does not match canonical and duplicate memories".to_owned(),
        )));
    }

    let now = Utc::now();
    sqlx::query(
        r"
        UPDATE memory_reviews
        SET status = 'resolved',
            decision = 'confirmed_duplicate',
            decision_reason = $2,
            actor_id = $3,
            actor_kind = $4,
            actor_principal_id = $7,
            actor_authenticated = $8,
            decided_at = $5,
            resulting_relationship_id = $6,
            version = version + 1,
            updated_at = $5
        WHERE id = $1
        ",
    )
    .bind(review_id.as_uuid())
    .bind(rel.explanation.as_deref())
    .bind(&actor.actor_id)
    .bind(actor.actor_kind.as_str())
    .bind(now)
    .bind(rel.id.as_uuid())
    .bind(actor.actor_principal_id.map(|p| p.0))
    .bind(actor.authenticated)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, review_id = %review_id, "failed resolving linked review");
        ApplicationError::Persistence("failed resolving linked memory review".to_owned())
    })?;

    insert_audit_event_tx(
        tx,
        &ReviewDecisionEvent {
            id: Uuid::new_v4(),
            review_id,
            event_kind: ReviewAuditEventKind::Resolved,
            previous_status: Some(review.status),
            new_status: MemoryReviewStatus::Resolved,
            decision: Some(MemoryReviewDecision::ConfirmedDuplicate),
            reason: rel.explanation.clone(),
            actor_id: actor.actor_id.clone(),
            actor_kind: actor.actor_kind,
            target_fingerprint: review.target_fingerprint,
            candidate_fingerprint: review.candidate_fingerprint,
            metadata: json!({ "relationship_id": rel.id.as_uuid() }),
            created_at: now,
        },
        Some(actor),
    )
    .await
}

async fn record_archive_on_review_tx(
    tx: &mut Transaction<'_, Postgres>,
    review_id: MemoryReviewId,
    archived: &MemoryRecord,
    reason: Option<&str>,
    actor: &ReviewActor,
) -> Result<Option<MemoryReview>, ApplicationError> {
    let Some(mut review) = fetch_review_for_update_tx(tx, review_id).await? else {
        return Ok(None);
    };
    let prev = review.status;
    let now = Utc::now();
    review.status = MemoryReviewStatus::Resolved;
    review.decision = Some(MemoryReviewDecision::ArchiveRedundantMemory);
    if let Some(r) = reason {
        review.decision_reason = Some(r.to_owned());
    }
    review.archived_memory_id = Some(archived.id);
    review.actor_id = Some(actor.actor_id.clone());
    review.actor_kind = Some(actor.actor_kind);
    review.decided_at = Some(now);
    review.version += 1;
    review.updated_at = now;

    sqlx::query(
        r"
        UPDATE memory_reviews
        SET status = 'resolved',
            decision = 'archive_redundant_memory',
            decision_reason = $2,
            archived_memory_id = $3,
            actor_id = $4,
            actor_kind = $5,
            actor_principal_id = $8,
            actor_authenticated = $9,
            decided_at = $6,
            version = $7,
            updated_at = $6
        WHERE id = $1
        ",
    )
    .bind(review.id.as_uuid())
    .bind(review.decision_reason.as_deref())
    .bind(archived.id.as_uuid())
    .bind(&actor.actor_id)
    .bind(actor.actor_kind.as_str())
    .bind(now)
    .bind(review.version)
    .bind(actor.actor_principal_id.map(|p| p.0))
    .bind(actor.authenticated)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, review_id = %review.id, "failed recording archive on review");
        ApplicationError::Persistence("failed updating review after archive".to_owned())
    })?;

    insert_audit_event_tx(
        tx,
        &ReviewDecisionEvent {
            id: Uuid::new_v4(),
            review_id: review.id,
            event_kind: ReviewAuditEventKind::Archived,
            previous_status: Some(prev),
            new_status: MemoryReviewStatus::Resolved,
            decision: Some(MemoryReviewDecision::ArchiveRedundantMemory),
            reason: reason.map(str::to_owned),
            actor_id: actor.actor_id.clone(),
            actor_kind: actor.actor_kind,
            target_fingerprint: review.target_fingerprint.clone(),
            candidate_fingerprint: review.candidate_fingerprint.clone(),
            metadata: json!({ "archived_memory_id": archived.id.as_uuid() }),
            created_at: now,
        },
        Some(actor),
    )
    .await?;

    Ok(Some(review))
}

async fn load_live_fingerprints(
    pool: &PgPool,
    review: &MemoryReview,
) -> Result<(Option<String>, Option<String>), ApplicationError> {
    let t_fp = match review.target_memory_id {
        Some(id) => fetch_live_memory_fingerprint(pool, id).await?,
        None => None,
    };
    let c_fp = match review.candidate_memory_id {
        Some(id) => fetch_live_memory_fingerprint(pool, id).await?,
        None => None,
    };
    Ok((t_fp, c_fp))
}

async fn fetch_live_memory_fingerprint(
    pool: &PgPool,
    id: MemoryId,
) -> Result<Option<String>, ApplicationError> {
    let row = sqlx::query(concat!(
        "SELECT ",
        super::memory_select_cols!(),
        " FROM memories WHERE id = $1"
    ))
    .bind(id.as_uuid())
    .fetch_optional(pool)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, memory_id = %id, "failed loading memory fingerprint");
        ApplicationError::Persistence("failed computing memory fingerprint".to_owned())
    })?;
    row.as_ref()
        .map(|r| super::map_memory_row(r).map(|rec| compute_memory_fingerprint(&rec)))
        .transpose()
}

fn opt_uuid_col(row: &PgRow, col: &str) -> Result<Option<Uuid>, ApplicationError> {
    row.try_get(col)
        .map_err(|e| ApplicationError::Persistence(format!("invalid {col}: {e}")))
}

fn str_col(row: &PgRow, col: &str) -> Result<String, ApplicationError> {
    row.try_get(col)
        .map_err(|e| ApplicationError::Persistence(format!("invalid {col}: {e}")))
}

fn map_review_row(row: &PgRow) -> Result<MemoryReview, ApplicationError> {
    let evidence_val: Value = row
        .try_get("evidence")
        .map_err(|e| ApplicationError::Persistence(format!("invalid evidence: {e}")))?;
    let evidence: Vec<AnalysisEvidence> = serde_json::from_value(evidence_val)
        .map_err(|e| ApplicationError::Persistence(format!("invalid evidence JSON: {e}")))?;

    let decision_raw: Option<String> = row
        .try_get("decision")
        .map_err(|e| ApplicationError::Persistence(format!("invalid decision: {e}")))?;
    let actor_kind_raw: Option<String> = row
        .try_get("actor_kind")
        .map_err(|e| ApplicationError::Persistence(format!("invalid actor_kind: {e}")))?;

    Ok(MemoryReview {
        id: MemoryReviewId::from_uuid(
            row.try_get("id")
                .map_err(|e| ApplicationError::Persistence(format!("invalid id: {e}")))?,
        ),
        pair_low_memory_id: opt_uuid_col(row, "pair_low_memory_id")?.map(MemoryId::from_uuid),
        pair_high_memory_id: opt_uuid_col(row, "pair_high_memory_id")?.map(MemoryId::from_uuid),
        target_memory_id: opt_uuid_col(row, "target_memory_id")?.map(MemoryId::from_uuid),
        candidate_memory_id: opt_uuid_col(row, "candidate_memory_id")?.map(MemoryId::from_uuid),
        target_version: row
            .try_get("target_version")
            .map_err(|e| ApplicationError::Persistence(format!("invalid target_version: {e}")))?,
        candidate_version: row.try_get("candidate_version").map_err(|e| {
            ApplicationError::Persistence(format!("invalid candidate_version: {e}"))
        })?,
        target_fingerprint: str_col(row, "target_fingerprint")?,
        candidate_fingerprint: str_col(row, "candidate_fingerprint")?,
        classification: MemoryComparisonClassification::from_str(&str_col(row, "classification")?)?,
        confidence: AnalysisConfidence::from_str(&str_col(row, "confidence")?)?,
        temporal_relationship: TemporalRelationship::from_str(&str_col(
            row,
            "temporal_relationship",
        )?)?,
        recommended_action: RecommendedReviewAction::from_str(&str_col(
            row,
            "recommended_action",
        )?)?,
        analysis_reason: str_col(row, "analysis_reason")?,
        evidence,
        status: MemoryReviewStatus::from_str(&str_col(row, "status")?)?,
        decision: decision_raw
            .as_deref()
            .map(MemoryReviewDecision::from_str)
            .transpose()?,
        decision_reason: row
            .try_get("decision_reason")
            .map_err(|e| ApplicationError::Persistence(format!("invalid decision_reason: {e}")))?,
        actor_id: row
            .try_get("actor_id")
            .map_err(|e| ApplicationError::Persistence(format!("invalid actor_id: {e}")))?,
        actor_kind: actor_kind_raw
            .as_deref()
            .map(ReviewActorKind::from_str)
            .transpose()?,
        decided_at: row
            .try_get("decided_at")
            .map_err(|e| ApplicationError::Persistence(format!("invalid decided_at: {e}")))?,
        resulting_relationship_id: opt_uuid_col(row, "resulting_relationship_id")?
            .map(MemoryRelationshipId::from_uuid),
        resulting_version_memory_id: opt_uuid_col(row, "resulting_version_memory_id")?
            .map(MemoryId::from_uuid),
        archived_memory_id: opt_uuid_col(row, "archived_memory_id")?.map(MemoryId::from_uuid),
        version: row
            .try_get("version")
            .map_err(|e| ApplicationError::Persistence(format!("invalid version: {e}")))?,
        stale_reason: row
            .try_get("stale_reason")
            .map_err(|e| ApplicationError::Persistence(format!("invalid stale_reason: {e}")))?,
        created_at: row
            .try_get("created_at")
            .map_err(|e| ApplicationError::Persistence(format!("invalid created_at: {e}")))?,
        updated_at: row
            .try_get("updated_at")
            .map_err(|e| ApplicationError::Persistence(format!("invalid updated_at: {e}")))?,
    })
}

fn map_relationship_row(row: &PgRow) -> Result<MemoryRelationship, ApplicationError> {
    let rel_raw: String = row
        .try_get("relationship_type")
        .map_err(|e| ApplicationError::Persistence(format!("invalid relationship_type: {e}")))?;
    let dec_raw: String = row
        .try_get("decision")
        .map_err(|e| ApplicationError::Persistence(format!("invalid decision: {e}")))?;
    let actor_kind_raw: String = row
        .try_get("actor_kind")
        .map_err(|e| ApplicationError::Persistence(format!("invalid actor_kind: {e}")))?;

    Ok(MemoryRelationship {
        id: MemoryRelationshipId::from_uuid(
            row.try_get("id")
                .map_err(|e| ApplicationError::Persistence(format!("invalid id: {e}")))?,
        ),
        canonical_memory_id: MemoryId::from_uuid(row.try_get("canonical_memory_id").map_err(
            |e| ApplicationError::Persistence(format!("invalid canonical_memory_id: {e}")),
        )?),
        duplicate_memory_id: MemoryId::from_uuid(row.try_get("duplicate_memory_id").map_err(
            |e| ApplicationError::Persistence(format!("invalid duplicate_memory_id: {e}")),
        )?),
        relationship_type: MemoryRelationshipType::from_str(&rel_raw)?,
        source_review_id: row
            .try_get::<Option<Uuid>, _>("source_review_id")
            .map_err(|e| ApplicationError::Persistence(format!("invalid source_review_id: {e}")))?
            .map(MemoryReviewId::from_uuid),
        decision: MemoryReviewDecision::from_str(&dec_raw)?,
        explanation: row
            .try_get("explanation")
            .map_err(|e| ApplicationError::Persistence(format!("invalid explanation: {e}")))?,
        actor_id: row
            .try_get("actor_id")
            .map_err(|e| ApplicationError::Persistence(format!("invalid actor_id: {e}")))?,
        actor_kind: ReviewActorKind::from_str(&actor_kind_raw)?,
        confirmed_at: row
            .try_get("confirmed_at")
            .map_err(|e| ApplicationError::Persistence(format!("invalid confirmed_at: {e}")))?,
        created_at: row
            .try_get("created_at")
            .map_err(|e| ApplicationError::Persistence(format!("invalid created_at: {e}")))?,
    })
}

fn map_decision_event_row(row: &PgRow) -> Result<ReviewDecisionEvent, ApplicationError> {
    let kind_raw: String = row
        .try_get("event_kind")
        .map_err(|e| ApplicationError::Persistence(format!("invalid event_kind: {e}")))?;
    let prev_raw: Option<String> = row
        .try_get("previous_status")
        .map_err(|e| ApplicationError::Persistence(format!("invalid previous_status: {e}")))?;
    let new_raw: String = row
        .try_get("new_status")
        .map_err(|e| ApplicationError::Persistence(format!("invalid new_status: {e}")))?;
    let dec_raw: Option<String> = row
        .try_get("decision")
        .map_err(|e| ApplicationError::Persistence(format!("invalid decision: {e}")))?;
    let actor_kind_raw: String = row
        .try_get("actor_kind")
        .map_err(|e| ApplicationError::Persistence(format!("invalid actor_kind: {e}")))?;

    Ok(ReviewDecisionEvent {
        id: row
            .try_get("id")
            .map_err(|e| ApplicationError::Persistence(format!("invalid id: {e}")))?,
        review_id: MemoryReviewId::from_uuid(
            row.try_get("review_id")
                .map_err(|e| ApplicationError::Persistence(format!("invalid review_id: {e}")))?,
        ),
        event_kind: ReviewAuditEventKind::from_str(&kind_raw)?,
        previous_status: prev_raw
            .as_deref()
            .map(MemoryReviewStatus::from_str)
            .transpose()?,
        new_status: MemoryReviewStatus::from_str(&new_raw)?,
        decision: dec_raw
            .as_deref()
            .map(MemoryReviewDecision::from_str)
            .transpose()?,
        reason: row
            .try_get("reason")
            .map_err(|e| ApplicationError::Persistence(format!("invalid reason: {e}")))?,
        actor_id: row
            .try_get("actor_id")
            .map_err(|e| ApplicationError::Persistence(format!("invalid actor_id: {e}")))?,
        actor_kind: ReviewActorKind::from_str(&actor_kind_raw)?,
        target_fingerprint: row.try_get("target_fingerprint").map_err(|e| {
            ApplicationError::Persistence(format!("invalid target_fingerprint: {e}"))
        })?,
        candidate_fingerprint: row.try_get("candidate_fingerprint").map_err(|e| {
            ApplicationError::Persistence(format!("invalid candidate_fingerprint: {e}"))
        })?,
        metadata: row
            .try_get("metadata")
            .map_err(|e| ApplicationError::Persistence(format!("invalid metadata: {e}")))?,
        created_at: row
            .try_get("created_at")
            .map_err(|e| ApplicationError::Persistence(format!("invalid created_at: {e}")))?,
    })
}
