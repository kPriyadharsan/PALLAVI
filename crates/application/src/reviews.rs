use std::collections::HashSet;
use std::sync::Arc;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use pallavi_domain::{
    AnalysisConfidence, AnalysisEvidence, DomainError, MemoryComparisonClassification, MemoryId,
    MemoryPairAnalysis, MemoryRecord, MemoryRelationship, MemoryRelationshipId, MemoryReview,
    MemoryReviewDecision, MemoryReviewId, MemoryReviewStatus, MemorySource, MemoryType,
    NewMemorySource, NewVersionInput, OrderedMemoryPair, OutboxEventId, RecommendedReviewAction,
    ReviewActor, ReviewDecisionEvent, SourceKind, TemporalRelationship, analyze_memory_pair,
    normalize_optional_reason, sha256_hex,
};
use serde_json::{Map, Value, json};

use crate::analysis::{AnalyzeMemoryInput, AnalyzeMemoryUseCase};
use crate::error::ApplicationError;
use crate::ports::{IdempotencyLease, MemoryRepository};

const DEFAULT_RESCAN_MAX_REVIEWS: u32 = 5;
const MAX_RESCAN_REVIEWS: u32 = 20;
const DEFAULT_RESCAN_CANDIDATE_LIMIT: u32 = 5;
const MAX_RESCAN_CANDIDATE_LIMIT: u32 = 15;

/// Persistence request to record a detected pair analysis as an auditable [`MemoryReview`].
#[derive(Debug, Clone)]
pub struct CreateMemoryReviewCommand {
    pub target_memory_id: MemoryId,
    pub candidate_memory_id: MemoryId,
    pub classification: MemoryComparisonClassification,
    pub confidence: AnalysisConfidence,
    pub temporal_relationship: TemporalRelationship,
    pub recommended_action: RecommendedReviewAction,
    pub analysis_reason: String,
    pub evidence: Vec<AnalysisEvidence>,
    pub actor: ReviewActor,
    pub force_reopen: bool,
}

impl CreateMemoryReviewCommand {
    /// Builds a review creation command directly from an M05.2 [`MemoryPairAnalysis`].
    #[must_use]
    pub fn from_pair_analysis(
        target_memory_id: MemoryId,
        pair: &MemoryPairAnalysis,
        actor: ReviewActor,
        force_reopen: bool,
    ) -> Self {
        Self {
            target_memory_id,
            candidate_memory_id: pair.candidate_memory_id,
            classification: pair.classification,
            confidence: pair.confidence,
            temporal_relationship: pair.temporal_relationship,
            recommended_action: pair.recommended_action,
            analysis_reason: pair.reason.clone(),
            evidence: pair.evidence.clone(),
            actor,
            force_reopen,
        }
    }
}

/// Outcome of persisting a detected review suggestion without duplicating identical pending/dismissed items.
#[derive(Debug, Clone, PartialEq)]
pub enum CreateMemoryReviewDisposition {
    Created,
    ExistingPending,
    SuppressedByDismissal,
}

#[derive(Debug, Clone)]
pub struct CreateMemoryReviewOutcome {
    pub disposition: CreateMemoryReviewDisposition,
    pub review: MemoryReview,
}

/// Paginated list filters for `GET /api/v1/memories/reviews`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListReviewsQuery {
    pub status: Option<MemoryReviewStatus>,
    pub memory_id: Option<MemoryId>,
    pub classification: Option<MemoryComparisonClassification>,
    pub limit: u32,
    pub offset: u32,
}

/// Paginated slice of [`MemoryReview`] records.
#[derive(Debug, Clone)]
pub struct MemoryReviewPage {
    pub items: Vec<MemoryReview>,
    pub total: u64,
    pub limit: u32,
    pub offset: u32,
}

/// Detailed review view including append-only decision history and live staleness status.
#[derive(Debug, Clone)]
pub struct MemoryReviewDetail {
    pub review: MemoryReview,
    pub currently_stale: bool,
    pub current_target_fingerprint: Option<String>,
    pub current_candidate_fingerprint: Option<String>,
    pub decision_history: Vec<ReviewDecisionEvent>,
}

/// Optional payload used when a review decision explicitly creates a new temporal memory version.
#[derive(Debug, Clone)]
pub struct ReviewVersionResolutionSpec {
    pub supersede_memory_id: Option<MemoryId>,
    pub memory_type: Option<MemoryType>,
    pub content: String,
    pub source_type: SourceKind,
    pub source_title: Option<String>,
    pub external_ref: Option<String>,
    pub importance: Option<f32>,
    pub confidence: Option<f32>,
    pub metadata: Value,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
    pub old_valid_until: Option<DateTime<Utc>>,
    pub supersession_reason: Option<String>,
}

/// Transactional resolution command for `POST /api/v1/memories/reviews/{review_id}/resolve`.
#[derive(Debug, Clone)]
pub struct ResolveMemoryReviewCommand {
    pub review_id: MemoryReviewId,
    pub decision: MemoryReviewDecision,
    pub actor: ReviewActor,
    pub reason: Option<String>,
    pub expected_version: Option<i32>,
    pub canonical_memory_id: Option<MemoryId>,
    pub archive_memory_id: Option<MemoryId>,
    pub version_update: Option<ReviewVersionResolutionSpec>,
}

/// Materialized source + version input derived for transactional [`MemoryReviewDecision::CreateNewVersion`].
#[derive(Debug, Clone)]
pub struct PreparedReviewVersionInput {
    pub supersede_memory_id: MemoryId,
    pub new_source: MemorySource,
    pub version_input: NewVersionInput,
}

/// Deferred idempotency callback serialized after a transactional review decision completes.
pub type ReviewIdempotencyFormatter =
    Box<dyn FnOnce(&ResolveMemoryReviewOutcome) -> Result<Value, ApplicationError> + Send>;

pub struct DeferredReviewIdempotency {
    pub lease: IdempotencyLease,
    pub status_code: u16,
    pub format_body: ReviewIdempotencyFormatter,
}

/// Full atomic result returned after resolving or advancing a [`MemoryReview`].
#[derive(Debug, Clone)]
pub struct ResolveMemoryReviewOutcome {
    pub review: MemoryReview,
    pub relationship: Option<MemoryRelationship>,
    pub superseded_memory: Option<MemoryRecord>,
    pub new_version_memory: Option<MemoryRecord>,
    pub archived_memory: Option<MemoryRecord>,
    pub outbox_event_ids: Vec<OutboxEventId>,
    pub decision_history: Vec<ReviewDecisionEvent>,
}

/// Explicit non-destructive duplicate relationship creation request.
#[derive(Debug, Clone)]
pub struct CreateDuplicateRelationshipCommand {
    pub canonical_memory_id: MemoryId,
    pub duplicate_memory_id: MemoryId,
    pub source_review_id: Option<MemoryReviewId>,
    pub explanation: Option<String>,
    pub actor: ReviewActor,
}

pub type RelationshipIdempotencyFormatter =
    Box<dyn FnOnce(&MemoryRelationship) -> Result<Value, ApplicationError> + Send>;

pub struct DeferredRelationshipIdempotency {
    pub lease: IdempotencyLease,
    pub status_code: u16,
    pub format_body: RelationshipIdempotencyFormatter,
}

/// Explicit Workflow E archival command targeting an already-confirmed duplicate relationship.
#[derive(Debug, Clone)]
pub struct ArchiveDuplicateRelationshipCommand {
    pub relationship_id: MemoryRelationshipId,
    pub actor: ReviewActor,
    pub reason: Option<String>,
}

pub type ArchiveDuplicateOutcomeFormatter =
    Box<dyn FnOnce(&ArchiveDuplicateRelationshipOutcome) -> Result<Value, ApplicationError> + Send>;

pub struct DeferredArchiveDuplicateIdempotency {
    pub lease: IdempotencyLease,
    pub status_code: u16,
    pub format_body: ArchiveDuplicateOutcomeFormatter,
}

#[derive(Debug, Clone)]
pub struct ArchiveDuplicateRelationshipOutcome {
    pub relationship: MemoryRelationship,
    pub canonical_memory: MemoryRecord,
    pub archived_memory: MemoryRecord,
    pub already_archived: bool,
    pub outbox_event_id: Option<OutboxEventId>,
    pub updated_review: Option<MemoryReview>,
}

/// Durable relationships and historical reviews associated with one memory.
#[derive(Debug, Clone)]
pub struct MemoryRelationshipsSummary {
    pub memory_id: MemoryId,
    pub duplicate_relationships: Vec<MemoryRelationship>,
    pub reviews: Vec<MemoryReview>,
}

/// Transactional port owning durable reviews, audit events, and confirmed duplicate links.
#[async_trait]
pub trait MemoryReviewStore: Send + Sync {
    async fn create_or_get_review(
        &self,
        cmd: CreateMemoryReviewCommand,
    ) -> Result<CreateMemoryReviewOutcome, ApplicationError>;

    async fn list_reviews(
        &self,
        query: ListReviewsQuery,
    ) -> Result<MemoryReviewPage, ApplicationError>;

    async fn get_review_with_history(
        &self,
        review_id: MemoryReviewId,
    ) -> Result<Option<MemoryReviewDetail>, ApplicationError>;

    async fn resolve_review(
        &self,
        cmd: ResolveMemoryReviewCommand,
        prepared_version: Option<PreparedReviewVersionInput>,
        idempotency: Option<DeferredReviewIdempotency>,
    ) -> Result<ResolveMemoryReviewOutcome, ApplicationError>;

    async fn create_duplicate_relationship(
        &self,
        cmd: CreateDuplicateRelationshipCommand,
        idempotency: Option<DeferredRelationshipIdempotency>,
    ) -> Result<MemoryRelationship, ApplicationError>;

    async fn archive_duplicate_relationship(
        &self,
        cmd: ArchiveDuplicateRelationshipCommand,
        idempotency: Option<DeferredArchiveDuplicateIdempotency>,
    ) -> Result<ArchiveDuplicateRelationshipOutcome, ApplicationError>;

    async fn list_relationships_for_memory(
        &self,
        memory_id: MemoryId,
    ) -> Result<MemoryRelationshipsSummary, ApplicationError>;

    async fn get_relationship(
        &self,
        _relationship_id: MemoryRelationshipId,
    ) -> Result<Option<MemoryRelationship>, ApplicationError> {
        Ok(None)
    }

    async fn list_rescan_memory_ids(
        &self,
        target_memory_id: Option<MemoryId>,
        limit: u32,
    ) -> Result<Vec<MemoryId>, ApplicationError>;
}

/// Input for recording a pair review directly between two stored memories.
#[derive(Debug, Clone)]
pub struct CreateReviewForPairInput {
    pub target_memory_id: MemoryId,
    pub candidate_memory_id: MemoryId,
    pub actor: ReviewActor,
    pub force_reopen: bool,
}

/// Orchestrates M05.3 review creation, queries, explicit decisions, and relationship management.
pub struct ReviewManagementUseCase {
    memory_repo: Arc<dyn MemoryRepository>,
    review_store: Arc<dyn MemoryReviewStore>,
}

impl ReviewManagementUseCase {
    pub fn new(
        memory_repo: Arc<dyn MemoryRepository>,
        review_store: Arc<dyn MemoryReviewStore>,
    ) -> Self {
        Self {
            memory_repo,
            review_store,
        }
    }

    /// Computes conservative pair analysis for `(target, candidate)` and persists/deduplicates a pending review.
    pub async fn create_for_pair(
        &self,
        input: CreateReviewForPairInput,
    ) -> Result<CreateMemoryReviewOutcome, ApplicationError> {
        let _ordered = OrderedMemoryPair::new(input.target_memory_id, input.candidate_memory_id)?;
        let target = self
            .memory_repo
            .find_by_id(input.target_memory_id)
            .await?
            .ok_or_else(|| {
                ApplicationError::from(DomainError::NotFound {
                    entity: "memory",
                    id: input.target_memory_id.to_string(),
                })
            })?;
        let candidate = self
            .memory_repo
            .find_by_id(input.candidate_memory_id)
            .await?
            .ok_or_else(|| {
                ApplicationError::from(DomainError::NotFound {
                    entity: "memory",
                    id: input.candidate_memory_id.to_string(),
                })
            })?;

        let pair = analyze_memory_pair(
            &target,
            &candidate,
            pallavi_domain::PairRetrievalSignals::default(),
        );
        let cmd = CreateMemoryReviewCommand::from_pair_analysis(
            target.id,
            &pair,
            input.actor,
            input.force_reopen,
        );
        self.review_store.create_or_get_review(cmd).await
    }

    pub async fn persist_analysis_pairs(
        &self,
        target_memory_id: MemoryId,
        pairs: &[MemoryPairAnalysis],
        actor: ReviewActor,
    ) -> Result<Vec<CreateMemoryReviewOutcome>, ApplicationError> {
        let mut outcomes = Vec::new();
        for pair in pairs {
            if matches!(
                pair.classification,
                MemoryComparisonClassification::Unrelated
            ) {
                continue;
            }
            let cmd = CreateMemoryReviewCommand::from_pair_analysis(
                target_memory_id,
                pair,
                actor.clone(),
                false,
            );
            outcomes.push(self.review_store.create_or_get_review(cmd).await?);
        }
        Ok(outcomes)
    }

    pub async fn list_reviews(
        &self,
        query: ListReviewsQuery,
    ) -> Result<MemoryReviewPage, ApplicationError> {
        self.review_store.list_reviews(query).await
    }

    pub async fn get_review(
        &self,
        review_id: MemoryReviewId,
    ) -> Result<MemoryReviewDetail, ApplicationError> {
        self.review_store
            .get_review_with_history(review_id)
            .await?
            .ok_or_else(|| {
                ApplicationError::from(DomainError::NotFound {
                    entity: "memory_review",
                    id: review_id.to_string(),
                })
            })
    }

    pub async fn prepare_resolution_version(
        &self,
        cmd: &ResolveMemoryReviewCommand,
    ) -> Result<Option<PreparedReviewVersionInput>, ApplicationError> {
        if cmd.decision == MemoryReviewDecision::Dismissed
            && normalize_optional_reason("reason", cmd.reason.as_deref())?.is_none()
        {
            return Err(ApplicationError::from(DomainError::Validation(
                "reason is required when dismissing a memory review suggestion".to_owned(),
            )));
        }

        if cmd.decision != MemoryReviewDecision::CreateNewVersion {
            return Ok(None);
        }

        let spec = cmd.version_update.as_ref().ok_or_else(|| {
            ApplicationError::from(DomainError::Validation(
                "version_update payload is required for create_new_version decision".to_owned(),
            ))
        })?;
        let detail = self.get_review(cmd.review_id).await?;
        let default_target = detail
            .review
            .candidate_memory_id
            .or(detail.review.target_memory_id)
            .ok_or_else(|| {
                ApplicationError::from(DomainError::Conflict(
                    "review no longer references an active memory to supersede".to_owned(),
                ))
            })?;
        let supersede_id = spec.supersede_memory_id.unwrap_or(default_target);
        if Some(supersede_id) != detail.review.target_memory_id
            && Some(supersede_id) != detail.review.candidate_memory_id
        {
            return Err(ApplicationError::from(DomainError::Validation(
                "supersede_memory_id must reference one of the two reviewed memories".to_owned(),
            )));
        }
        Ok(Some(prepare_review_version_input(
            cmd.review_id,
            supersede_id,
            spec,
        )?))
    }

    pub async fn resolve_review(
        &self,
        cmd: ResolveMemoryReviewCommand,
        idempotency: Option<DeferredReviewIdempotency>,
    ) -> Result<ResolveMemoryReviewOutcome, ApplicationError> {
        let prepared_version = self.prepare_resolution_version(&cmd).await?;
        self.review_store
            .resolve_review(cmd, prepared_version, idempotency)
            .await
    }

    pub async fn get_relationship(
        &self,
        relationship_id: MemoryRelationshipId,
    ) -> Result<Option<MemoryRelationship>, ApplicationError> {
        self.review_store.get_relationship(relationship_id).await
    }

    pub async fn create_duplicate_relationship(
        &self,
        cmd: CreateDuplicateRelationshipCommand,
        idempotency: Option<DeferredRelationshipIdempotency>,
    ) -> Result<MemoryRelationship, ApplicationError> {
        MemoryRelationship::validate_pair(cmd.canonical_memory_id, cmd.duplicate_memory_id)?;
        self.review_store
            .create_duplicate_relationship(cmd, idempotency)
            .await
    }

    pub async fn archive_duplicate_relationship(
        &self,
        cmd: ArchiveDuplicateRelationshipCommand,
        idempotency: Option<DeferredArchiveDuplicateIdempotency>,
    ) -> Result<ArchiveDuplicateRelationshipOutcome, ApplicationError> {
        self.review_store
            .archive_duplicate_relationship(cmd, idempotency)
            .await
    }

    pub async fn list_relationships(
        &self,
        memory_id: MemoryId,
    ) -> Result<MemoryRelationshipsSummary, ApplicationError> {
        self.review_store
            .list_relationships_for_memory(memory_id)
            .await
    }
}

/// Input options for bounded stale/changed review rescanning without scanning all memories.
#[derive(Debug, Clone)]
pub struct RescanReviewsInput {
    pub memory_id: Option<MemoryId>,
    pub max_reviews: u32,
    pub candidate_limit: u32,
    pub actor: ReviewActor,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RescanReviewsReport {
    pub scanned_memory_ids: Vec<MemoryId>,
    pub reviews_created: usize,
    pub reviews_existing: usize,
    pub reviews_suppressed: usize,
}

/// Re-evaluates stale or changed review candidates using M03 hybrid retrieval while keeping
/// single-model residency (`enable_reranking: false`) and avoiding full-table PostgreSQL scans.
pub struct RescanReviewsUseCase {
    review_store: Arc<dyn MemoryReviewStore>,
    review_manager: Arc<ReviewManagementUseCase>,
    analyze: Arc<AnalyzeMemoryUseCase>,
}

impl RescanReviewsUseCase {
    pub fn new(
        review_store: Arc<dyn MemoryReviewStore>,
        review_manager: Arc<ReviewManagementUseCase>,
        analyze: Arc<AnalyzeMemoryUseCase>,
    ) -> Self {
        Self {
            review_store,
            review_manager,
            analyze,
        }
    }

    pub async fn execute(
        &self,
        input: RescanReviewsInput,
    ) -> Result<RescanReviewsReport, ApplicationError> {
        let max_reviews = if input.max_reviews == 0 {
            DEFAULT_RESCAN_MAX_REVIEWS
        } else {
            input.max_reviews.min(MAX_RESCAN_REVIEWS)
        };
        let candidate_limit = if input.candidate_limit == 0 {
            DEFAULT_RESCAN_CANDIDATE_LIMIT
        } else {
            input.candidate_limit.min(MAX_RESCAN_CANDIDATE_LIMIT)
        };

        let memory_ids = self
            .review_store
            .list_rescan_memory_ids(input.memory_id, max_reviews)
            .await?;
        let mut seen = HashSet::new();
        let mut scanned = Vec::new();
        let mut reviews_created = 0;
        let mut reviews_existing = 0;
        let mut reviews_suppressed = 0;

        for mem_id in memory_ids {
            if !seen.insert(mem_id) {
                continue;
            }
            let analysis = match self
                .analyze
                .execute(AnalyzeMemoryInput {
                    memory_id: mem_id,
                    candidate_limit,
                    include_historical: true,
                    enable_reranking: false,
                })
                .await
            {
                Ok(res) => res,
                Err(ApplicationError::Domain(DomainError::NotFound { .. })) => continue,
                Err(err) => return Err(err),
            };
            scanned.push(mem_id);

            let outcomes = self
                .review_manager
                .persist_analysis_pairs(mem_id, &analysis.analysis, input.actor.clone())
                .await?;
            for outcome in outcomes {
                match outcome.disposition {
                    CreateMemoryReviewDisposition::Created => reviews_created += 1,
                    CreateMemoryReviewDisposition::ExistingPending => reviews_existing += 1,
                    CreateMemoryReviewDisposition::SuppressedByDismissal => {
                        reviews_suppressed += 1;
                    }
                }
            }
        }

        Ok(RescanReviewsReport {
            scanned_memory_ids: scanned,
            reviews_created,
            reviews_existing,
            reviews_suppressed,
        })
    }
}

fn prepare_review_version_input(
    review_id: MemoryReviewId,
    supersede_memory_id: MemoryId,
    spec: &ReviewVersionResolutionSpec,
) -> Result<PreparedReviewVersionInput, ApplicationError> {
    let recorded_at = Utc::now();
    let trimmed = spec.content.trim();
    let content_hash = sha256_hex(trimmed.as_bytes());

    let mut source_meta = Map::new();
    source_meta.insert(
        "source_type".to_owned(),
        Value::String(spec.source_type.as_str().to_owned()),
    );
    source_meta.insert(
        "content_hash_sha256".to_owned(),
        Value::String(content_hash.clone()),
    );
    source_meta.insert("ingested_at".to_owned(), json!(recorded_at));
    source_meta.insert(
        "ingestion_mode".to_owned(),
        Value::String("review_version_resolution".to_owned()),
    );
    source_meta.insert(
        "source_review_id".to_owned(),
        Value::String(review_id.as_uuid().to_string()),
    );

    let new_source = MemorySource::new(NewMemorySource {
        kind: spec.source_type,
        uri: None,
        title: spec.source_title.clone(),
        external_ref: spec.external_ref.clone(),
        metadata: Value::Object(source_meta),
    })?;

    let mut memory_meta = match &spec.metadata {
        Value::Null => Map::new(),
        Value::Object(map) => map.clone(),
        _ => {
            return Err(ApplicationError::from(DomainError::Validation(
                "metadata must be a JSON object".to_owned(),
            )));
        }
    };
    memory_meta.insert(
        "provenance".to_owned(),
        json!({
            "source_type": new_source.kind.as_str(),
            "source_title": new_source.title,
            "external_ref": new_source.external_ref,
            "content_hash_sha256": content_hash,
            "ingestion_mode": "review_version_resolution",
            "source_review_id": review_id.as_uuid(),
            "supersedes_memory_id": supersede_memory_id.as_uuid(),
            "recorded_at": recorded_at,
        }),
    );

    let version_input = NewVersionInput {
        memory_type: spec.memory_type,
        content: spec.content.clone(),
        source: new_source.kind.as_str().to_owned(),
        source_id: Some(new_source.id),
        importance: spec.importance,
        confidence: spec.confidence,
        metadata: Value::Object(memory_meta),
        valid_from: spec.valid_from,
        valid_until: spec.valid_until,
        old_valid_until: spec.old_valid_until,
        supersession_reason: spec.supersession_reason.clone(),
    };

    Ok(PreparedReviewVersionInput {
        supersede_memory_id,
        new_source,
        version_input,
    })
}

#[cfg(test)]
mod tests {
    use pallavi_domain::NewMemoryRecord;

    use super::*;

    #[test]
    fn prepare_review_version_attaches_review_provenance_without_inventing_dates() {
        let rev_id = MemoryReviewId::new();
        let mem_id = MemoryId::new();
        let spec = ReviewVersionResolutionSpec {
            supersede_memory_id: Some(mem_id),
            memory_type: Some(MemoryType::Preference),
            content: "I now prefer Rust for backend systems.".to_owned(),
            source_type: SourceKind::Manual,
            source_title: Some("Review confirmation".to_owned()),
            external_ref: None,
            importance: Some(0.9),
            confidence: Some(1.0),
            metadata: json!({"tags": ["rust"]}),
            valid_from: None,
            valid_until: None,
            old_valid_until: None,
            supersession_reason: Some("Confirmed preference change via review".to_owned()),
        };

        let prepared = prepare_review_version_input(rev_id, mem_id, &spec).unwrap();
        assert_eq!(prepared.supersede_memory_id, mem_id);
        assert!(prepared.version_input.valid_from.is_none());
        assert!(prepared.version_input.valid_until.is_none());
        assert_eq!(
            prepared.version_input.metadata["provenance"]["source_review_id"],
            json!(rev_id.as_uuid())
        );

        let rec = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Preference,
            content: "I prefer Python.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.7,
            confidence: 0.9,
            metadata: json!({}),
        })
        .unwrap();
        let mut old = rec;
        let v2 = old
            .supersede_with_new_version(prepared.version_input)
            .unwrap();
        assert_eq!(v2.supersedes_memory_id, Some(old.id));
    }
}
