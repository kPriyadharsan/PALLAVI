use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode};
use chrono::Utc;
use pallavi_api::build_router;
use pallavi_api::state::{AppState, MemoryServices, ReviewServices, SemanticServices};
use pallavi_application::{
    AnalyzeMemoryUseCase, ApplicationError, ArchiveDuplicateRelationshipCommand,
    ArchiveDuplicateRelationshipOutcome, ArchiveMemoryUseCase, AssembleContextUseCase,
    CheckReadinessUseCase, ConservativeEstimatedTokenCounter, ContextAssemblyPolicy,
    CreateDuplicateRelationshipCommand, CreateManualMemoryUseCase, CreateMemoryReviewCommand,
    CreateMemoryReviewDisposition, CreateMemoryReviewOutcome, CreateMemoryVersionUseCase,
    DeferredArchiveDuplicateIdempotency, DeferredRelationshipIdempotency,
    DeferredReviewIdempotency, DeleteMemoryUseCase, DenseSparseEmbedding, DependencyCheckResult,
    DependencyHealthState, DependencyProbe, EmbeddingBatchResult, EmbeddingHealth, EmbeddingInput,
    EmbeddingProvider, ExtractionHealth, ExtractionProvider, ExtractionRequest, ExtractionResponse,
    GetIndexingHealthUseCase, GetIngestionHealthUseCase, GetMemoryHistoryUseCase, GetMemoryUseCase,
    IdempotencyCompletion, IngestMemoryUseCase, ListMemoriesQuery, ListMemoriesUseCase,
    ListReviewsQuery, MemoryPage, MemoryRelationshipsSummary, MemoryRepository, MemoryReviewDetail,
    MemoryReviewPage, MemoryReviewStore, OutboxRepository, PreparedReviewVersionInput,
    ReindexMemoriesUseCase, RescanReviewsUseCase, ResolveMemoryReviewCommand,
    ResolveMemoryReviewOutcome, ReviewManagementUseCase, SearchMemoriesUseCase, SparseVectorData,
    TransactionalMemoryStore, VectorCollectionSpec, VectorCollectionStatus, VectorDistanceMetric,
    VectorFilter, VectorSearchHit, VectorSearchQuery, VectorStore, VectorUpsertPoint,
};
use pallavi_domain::{
    DEFAULT_MAX_DOCUMENT_BYTES, DomainError, MemoryId, MemoryLifecycleStatus, MemoryRecord,
    MemoryRelationship, MemoryRelationshipId, MemoryRelationshipType, MemoryReview,
    MemoryReviewDecision, MemoryReviewId, MemoryReviewStatus, MemoryType, NewMemoryRecord,
    OrderedMemoryPair, OutboxEvent, OutboxEventId, OutboxStatus, ReviewAuditEventKind,
    ReviewDecisionEvent, compute_memory_fingerprint, normalize_optional_reason,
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
    ) -> Result<ExtractionResponse, ApplicationError> {
        Err(ApplicationError::ExtractionNotConfigured(
            "not configured".to_owned(),
        ))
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

#[derive(Default)]
struct InMemoryReviewEnv {
    memories: Mutex<HashMap<MemoryId, MemoryRecord>>,
    outbox: Mutex<Vec<OutboxEvent>>,
    reviews: Mutex<HashMap<MemoryReviewId, MemoryReview>>,
    audit: Mutex<HashMap<MemoryReviewId, Vec<ReviewDecisionEvent>>>,
    relationships: Mutex<HashMap<MemoryRelationshipId, MemoryRelationship>>,
}

#[async_trait]
impl MemoryRepository for InMemoryReviewEnv {
    async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationError> {
        self.memories
            .lock()
            .unwrap()
            .insert(memory.id, memory.clone());
        Ok(())
    }

    async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError> {
        Ok(self.memories.lock().unwrap().get(&id).cloned())
    }

    async fn list_recent(
        &self,
        _memory_type: Option<MemoryType>,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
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

    async fn list_page(&self, query: ListMemoriesQuery) -> Result<MemoryPage, ApplicationError> {
        let items: Vec<MemoryRecord> = self
            .memories
            .lock()
            .unwrap()
            .values()
            .take(query.limit as usize)
            .cloned()
            .collect();
        Ok(MemoryPage {
            total: items.len() as u64,
            items,
            limit: query.limit,
            offset: query.offset,
        })
    }

    async fn delete(&self, id: MemoryId) -> Result<bool, ApplicationError> {
        Ok(self.memories.lock().unwrap().remove(&id).is_some())
    }
}

#[async_trait]
impl TransactionalMemoryStore for InMemoryReviewEnv {
    async fn save_manual_memory(
        &self,
        _source: Option<&pallavi_domain::MemorySource>,
        memory: &MemoryRecord,
        event: &OutboxEvent,
        _idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationError> {
        self.memories
            .lock()
            .unwrap()
            .insert(memory.id, memory.clone());
        self.outbox.lock().unwrap().push(event.clone());
        Ok(())
    }

    async fn save_ingested_batch(
        &self,
        _source: &pallavi_domain::MemorySource,
        memories: &[MemoryRecord],
        events: &[OutboxEvent],
        _idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationError> {
        let mut guard = self.memories.lock().unwrap();
        for m in memories {
            guard.insert(m.id, m.clone());
        }
        self.outbox.lock().unwrap().extend(events.iter().cloned());
        Ok(())
    }

    async fn delete_memory_with_event(
        &self,
        memory_id: MemoryId,
        event: &OutboxEvent,
    ) -> Result<bool, ApplicationError> {
        let ok = self.memories.lock().unwrap().remove(&memory_id).is_some();
        if ok {
            self.outbox.lock().unwrap().push(event.clone());
        }
        Ok(ok)
    }
}

#[async_trait]
impl OutboxRepository for InMemoryReviewEnv {
    async fn create_event(&self, event: &OutboxEvent) -> Result<(), ApplicationError> {
        self.outbox.lock().unwrap().push(event.clone());
        Ok(())
    }

    async fn recover_expired_leases(
        &self,
    ) -> Result<pallavi_application::OutboxRecoveryReport, ApplicationError> {
        Ok(pallavi_application::OutboxRecoveryReport::default())
    }

    async fn claim_pending(
        &self,
        _worker_id: &str,
        _lease_duration: Duration,
        _limit: u32,
    ) -> Result<Vec<OutboxEvent>, ApplicationError> {
        Ok(Vec::new())
    }

    async fn mark_processed(
        &self,
        _event_id: OutboxEventId,
        _worker_id: &str,
    ) -> Result<bool, ApplicationError> {
        Ok(true)
    }

    async fn record_failure(
        &self,
        _event_id: OutboxEventId,
        _worker_id: &str,
        _error: &str,
        _retry_at: chrono::DateTime<Utc>,
    ) -> Result<OutboxStatus, ApplicationError> {
        Ok(OutboxStatus::Failed)
    }
}

#[async_trait]
impl EmbeddingProvider for InMemoryReviewEnv {
    async fn embed_batch(
        &self,
        inputs: Vec<EmbeddingInput>,
    ) -> Result<pallavi_application::EmbeddingBatchResult, ApplicationError> {
        Ok(EmbeddingBatchResult {
            model: "mock-bge-m3".to_owned(),
            dimension: 4,
            embeddings: inputs
                .into_iter()
                .map(|i| DenseSparseEmbedding {
                    id: i.id,
                    dense: vec![0.5, 0.5, 0.5, 0.5],
                    sparse: Some(SparseVectorData {
                        indices: vec![1],
                        values: vec![1.0],
                    }),
                })
                .collect(),
        })
    }

    async fn health(&self) -> EmbeddingHealth {
        EmbeddingHealth {
            configured: true,
            available: true,
            status: "ready".to_owned(),
            provider: Some("mock".to_owned()),
            model: "mock-bge-m3".to_owned(),
            device: "cpu".to_owned(),
            dimension: 4,
            model_path: None,
            detail: "mock".to_owned(),
        }
    }
}

#[async_trait]
impl VectorStore for InMemoryReviewEnv {
    async fn ensure_collection(
        &self,
        _spec: &VectorCollectionSpec,
    ) -> Result<bool, ApplicationError> {
        Ok(false)
    }

    async fn upsert_points(
        &self,
        _collection_name: &str,
        _points: Vec<VectorUpsertPoint>,
    ) -> Result<(), ApplicationError> {
        Ok(())
    }

    async fn search(
        &self,
        _query: VectorSearchQuery,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
        Ok(Vec::new())
    }

    async fn search_dense(
        &self,
        _collection_name: &str,
        _dense_vector: Vec<f32>,
        _limit: u64,
        _filter: Option<&VectorFilter>,
        _score_threshold: Option<f32>,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
        Ok(self
            .memories
            .lock()
            .unwrap()
            .keys()
            .map(|id| VectorSearchHit {
                memory_id: *id,
                score: 0.9,
            })
            .collect())
    }

    async fn collection_status(
        &self,
        collection_name: &str,
    ) -> Result<VectorCollectionStatus, ApplicationError> {
        Ok(VectorCollectionStatus {
            collection_name: collection_name.to_owned(),
            exists: true,
            points_count: Some(self.memories.lock().unwrap().len() as u64),
            detail: "ok".to_owned(),
        })
    }

    async fn delete_by_memory_id(
        &self,
        _collection_name: &str,
        _memory_id: MemoryId,
    ) -> Result<(), ApplicationError> {
        Ok(())
    }
}

#[async_trait]
impl MemoryReviewStore for InMemoryReviewEnv {
    async fn create_or_get_review(
        &self,
        cmd: CreateMemoryReviewCommand,
    ) -> Result<CreateMemoryReviewOutcome, ApplicationError> {
        let pair = OrderedMemoryPair::new(cmd.target_memory_id, cmd.candidate_memory_id)?;
        let (target, cand) =
            {
                let guard = self.memories.lock().unwrap();
                let t = guard.get(&cmd.target_memory_id).cloned().ok_or_else(|| {
                    DomainError::NotFound {
                        entity: "memory",
                        id: cmd.target_memory_id.to_string(),
                    }
                })?;
                let c = guard
                    .get(&cmd.candidate_memory_id)
                    .cloned()
                    .ok_or_else(|| DomainError::NotFound {
                        entity: "memory",
                        id: cmd.candidate_memory_id.to_string(),
                    })?;
                (t, c)
            };
        let target_fp = compute_memory_fingerprint(&target);
        let cand_fp = compute_memory_fingerprint(&cand);

        let mut reviews = self.reviews.lock().unwrap();
        for existing in reviews.values() {
            if existing.pair_low_memory_id == Some(pair.low_id)
                && existing.pair_high_memory_id == Some(pair.high_id)
                && existing.target_fingerprint == target_fp
                && existing.candidate_fingerprint == cand_fp
            {
                if existing.status == MemoryReviewStatus::Pending {
                    return Ok(CreateMemoryReviewOutcome {
                        disposition: CreateMemoryReviewDisposition::ExistingPending,
                        review: existing.clone(),
                    });
                }
                if !cmd.force_reopen && existing.status == MemoryReviewStatus::Dismissed {
                    return Ok(CreateMemoryReviewOutcome {
                        disposition: CreateMemoryReviewDisposition::SuppressedByDismissal,
                        review: existing.clone(),
                    });
                }
            }
        }

        let now = Utc::now();
        let review = MemoryReview {
            id: MemoryReviewId::new(),
            pair_low_memory_id: Some(pair.low_id),
            pair_high_memory_id: Some(pair.high_id),
            target_memory_id: Some(target.id),
            candidate_memory_id: Some(cand.id),
            target_version: target.version,
            candidate_version: cand.version,
            target_fingerprint: target_fp.clone(),
            candidate_fingerprint: cand_fp.clone(),
            classification: cmd.classification,
            confidence: cmd.confidence,
            temporal_relationship: cmd.temporal_relationship,
            recommended_action: cmd.recommended_action,
            analysis_reason: cmd.analysis_reason,
            evidence: cmd.evidence,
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
        reviews.insert(review.id, review.clone());
        self.audit.lock().unwrap().insert(
            review.id,
            vec![ReviewDecisionEvent {
                id: Uuid::new_v4(),
                review_id: review.id,
                event_kind: ReviewAuditEventKind::Created,
                previous_status: None,
                new_status: MemoryReviewStatus::Pending,
                decision: None,
                reason: Some(review.analysis_reason.clone()),
                actor_id: cmd.actor.actor_id,
                actor_kind: cmd.actor.actor_kind,
                target_fingerprint: target_fp,
                candidate_fingerprint: cand_fp,
                metadata: json!({}),
                created_at: now,
            }],
        );
        Ok(CreateMemoryReviewOutcome {
            disposition: CreateMemoryReviewDisposition::Created,
            review,
        })
    }

    async fn list_reviews(
        &self,
        query: ListReviewsQuery,
    ) -> Result<MemoryReviewPage, ApplicationError> {
        let items: Vec<MemoryReview> = self
            .reviews
            .lock()
            .unwrap()
            .values()
            .filter(|r| query.status.is_none_or(|s| r.status == s))
            .filter(|r| {
                query.memory_id.is_none_or(|m| {
                    r.target_memory_id == Some(m) || r.candidate_memory_id == Some(m)
                })
            })
            .cloned()
            .collect();
        Ok(MemoryReviewPage {
            total: items.len() as u64,
            items,
            limit: query.limit,
            offset: query.offset,
        })
    }

    async fn get_review_with_history(
        &self,
        review_id: MemoryReviewId,
    ) -> Result<Option<MemoryReviewDetail>, ApplicationError> {
        let Some(review) = self.reviews.lock().unwrap().get(&review_id).cloned() else {
            return Ok(None);
        };
        let history = self
            .audit
            .lock()
            .unwrap()
            .get(&review_id)
            .cloned()
            .unwrap_or_default();
        Ok(Some(MemoryReviewDetail {
            currently_stale: review.status == MemoryReviewStatus::Stale,
            current_target_fingerprint: Some(review.target_fingerprint.clone()),
            current_candidate_fingerprint: Some(review.candidate_fingerprint.clone()),
            review,
            decision_history: history,
        }))
    }

    async fn resolve_review(
        &self,
        cmd: ResolveMemoryReviewCommand,
        _prepared_version: Option<PreparedReviewVersionInput>,
        _idempotency: Option<DeferredReviewIdempotency>,
    ) -> Result<ResolveMemoryReviewOutcome, ApplicationError> {
        let reason = normalize_optional_reason("reason", cmd.reason.as_deref())?;
        let mut reviews = self.reviews.lock().unwrap();
        let review = reviews
            .get_mut(&cmd.review_id)
            .ok_or_else(|| DomainError::NotFound {
                entity: "memory_review",
                id: cmd.review_id.to_string(),
            })?;
        if review.status != MemoryReviewStatus::Pending {
            return Err(ApplicationError::from(DomainError::Conflict(
                "review is not pending".to_owned(),
            )));
        }

        let target_id = review.target_memory_id.unwrap();
        let cand_id = review.candidate_memory_id.unwrap();
        let now = Utc::now();
        let prev = review.status;
        let mut rel_out = None;
        if cmd.decision == MemoryReviewDecision::ConfirmedDuplicate {
            let canon = cmd.canonical_memory_id.unwrap_or(target_id);
            let dup = if canon == target_id {
                cand_id
            } else {
                target_id
            };
            let rel = MemoryRelationship {
                id: MemoryRelationshipId::new(),
                canonical_memory_id: canon,
                duplicate_memory_id: dup,
                relationship_type: MemoryRelationshipType::Duplicate,
                source_review_id: Some(review.id),
                decision: MemoryReviewDecision::ConfirmedDuplicate,
                explanation: reason.clone(),
                actor_id: cmd.actor.actor_id.clone(),
                actor_kind: cmd.actor.actor_kind,
                confirmed_at: now,
                created_at: now,
            };
            self.relationships
                .lock()
                .unwrap()
                .insert(rel.id, rel.clone());
            review.resulting_relationship_id = Some(rel.id);
            rel_out = Some(rel);
        }

        review.status = cmd.decision.target_status();
        review.decision = Some(cmd.decision);
        review.decision_reason.clone_from(&reason);
        review.actor_id = Some(cmd.actor.actor_id.clone());
        review.actor_kind = Some(cmd.actor.actor_kind);
        review.decided_at = Some(now);
        review.version += 1;
        review.updated_at = now;

        let mut audit = self.audit.lock().unwrap();
        let hist = audit.entry(review.id).or_default();
        hist.push(ReviewDecisionEvent {
            id: Uuid::new_v4(),
            review_id: review.id,
            event_kind: ReviewAuditEventKind::Resolved,
            previous_status: Some(prev),
            new_status: review.status,
            decision: review.decision,
            reason,
            actor_id: cmd.actor.actor_id,
            actor_kind: cmd.actor.actor_kind,
            target_fingerprint: review.target_fingerprint.clone(),
            candidate_fingerprint: review.candidate_fingerprint.clone(),
            metadata: json!({}),
            created_at: now,
        });

        Ok(ResolveMemoryReviewOutcome {
            review: review.clone(),
            relationship: rel_out,
            superseded_memory: None,
            new_version_memory: None,
            archived_memory: None,
            outbox_event_ids: Vec::new(),
            decision_history: hist.clone(),
        })
    }

    async fn create_duplicate_relationship(
        &self,
        cmd: CreateDuplicateRelationshipCommand,
        _idempotency: Option<DeferredRelationshipIdempotency>,
    ) -> Result<MemoryRelationship, ApplicationError> {
        let now = Utc::now();
        let rel = MemoryRelationship {
            id: MemoryRelationshipId::new(),
            canonical_memory_id: cmd.canonical_memory_id,
            duplicate_memory_id: cmd.duplicate_memory_id,
            relationship_type: MemoryRelationshipType::Duplicate,
            source_review_id: cmd.source_review_id,
            decision: MemoryReviewDecision::ConfirmedDuplicate,
            explanation: cmd.explanation,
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
    ) -> Result<ArchiveDuplicateRelationshipOutcome, ApplicationError> {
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
        let mut memories = self.memories.lock().unwrap();
        let canon = memories.get(&rel.canonical_memory_id).cloned().unwrap();
        let mut dup = memories.get(&rel.duplicate_memory_id).cloned().unwrap();
        dup.archive()?;
        memories.insert(dup.id, dup.clone());
        Ok(ArchiveDuplicateRelationshipOutcome {
            relationship: rel,
            canonical_memory: canon,
            archived_memory: dup,
            already_archived: false,
            outbox_event_id: Some(OutboxEventId::new()),
            updated_review: None,
        })
    }

    async fn list_relationships_for_memory(
        &self,
        memory_id: MemoryId,
    ) -> Result<MemoryRelationshipsSummary, ApplicationError> {
        let duplicate_relationships = self
            .relationships
            .lock()
            .unwrap()
            .values()
            .filter(|r| r.canonical_memory_id == memory_id || r.duplicate_memory_id == memory_id)
            .cloned()
            .collect();
        let reviews = self
            .reviews
            .lock()
            .unwrap()
            .values()
            .filter(|r| {
                r.target_memory_id == Some(memory_id) || r.candidate_memory_id == Some(memory_id)
            })
            .cloned()
            .collect();
        Ok(MemoryRelationshipsSummary {
            memory_id,
            duplicate_relationships,
            reviews,
        })
    }

    async fn list_rescan_memory_ids(
        &self,
        target_memory_id: Option<MemoryId>,
        _limit: u32,
    ) -> Result<Vec<MemoryId>, ApplicationError> {
        Ok(target_memory_id.into_iter().collect())
    }
}

fn build_review_app() -> (axum::Router, Arc<InMemoryReviewEnv>) {
    let store = Arc::new(InMemoryReviewEnv::default());
    let extractor = Arc::new(StubExtractor);
    let spec = VectorCollectionSpec {
        collection_name: "pallavi_memories".to_owned(),
        dense_vector_name: "dense".to_owned(),
        dense_dimension: 4,
        distance: VectorDistanceMetric::Cosine,
        sparse_vector_name: "sparse".to_owned(),
        on_disk_payload: true,
        sparse_use_idf: false,
    };
    let readiness = Arc::new(CheckReadinessUseCase::new(vec![
        Arc::new(UpProbe("postgres")),
        Arc::new(UpProbe("qdrant")),
    ]));
    let memory_services = MemoryServices {
        create_manual: Arc::new(CreateManualMemoryUseCase::new(store.clone())),
        create_version: Arc::new(CreateMemoryVersionUseCase::new(store.clone())),
        ingest: Arc::new(IngestMemoryUseCase::new(
            extractor.clone(),
            store.clone(),
            DEFAULT_MAX_DOCUMENT_BYTES,
        )),
        get: Arc::new(GetMemoryUseCase::new(store.clone())),
        get_history: Arc::new(GetMemoryHistoryUseCase::new(store.clone())),
        list: Arc::new(ListMemoriesUseCase::new(store.clone())),
        archive: Arc::new(ArchiveMemoryUseCase::new(store.clone())),
        delete: Arc::new(DeleteMemoryUseCase::new(store.clone(), store.clone())),
        ingestion_health: Arc::new(GetIngestionHealthUseCase::new(extractor)),
        idempotency: None,
        max_document_bytes: DEFAULT_MAX_DOCUMENT_BYTES,
    };
    let search = Arc::new(SearchMemoriesUseCase::new(
        store.clone(),
        store.clone(),
        store.clone(),
        spec.clone(),
        60,
    ));
    let analyze = Arc::new(AnalyzeMemoryUseCase::new(store.clone(), search.clone()));
    let semantic_services = SemanticServices {
        search: search.clone(),
        context: Arc::new(AssembleContextUseCase::new(
            search,
            Arc::new(ConservativeEstimatedTokenCounter),
            ContextAssemblyPolicy::default(),
            60,
        )),
        analyze: analyze.clone(),
        reindex: Arc::new(ReindexMemoriesUseCase::new(
            store.clone(),
            store.clone(),
            store.clone(),
            store.clone(),
            spec.clone(),
            50,
        )),
        indexing_health: Arc::new(GetIndexingHealthUseCase::new(
            store.clone(),
            store.clone(),
            store.clone(),
            spec.collection_name,
        )),
    };
    let manager = Arc::new(ReviewManagementUseCase::new(store.clone(), store.clone()));
    let review_services = ReviewServices {
        manager: manager.clone(),
        rescan: Arc::new(RescanReviewsUseCase::new(store.clone(), manager, analyze)),
        idempotency: None,
    };

    let state = AppState::with_memory_services(readiness, memory_services)
        .with_semantic_services(semantic_services)
        .with_review_services(review_services);
    let cors = CorsConfig {
        allowed_origins: vec!["http://localhost:3000".to_owned()],
    };
    (
        build_router(state, &cors, Duration::from_secs(5)).unwrap(),
        store,
    )
}

async fn json_body(response: axum::response::Response) -> Value {
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

async fn seed_berlin_pair(store: &InMemoryReviewEnv) -> (MemoryRecord, MemoryRecord) {
    let m1 = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "User lives in Chennai.".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.9,
        confidence: 1.0,
        metadata: json!({}),
    })
    .unwrap();
    let m2 = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "  user lives in chennai ".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.8,
        confidence: 0.9,
        metadata: json!({}),
    })
    .unwrap();
    store.insert(&m1).await.unwrap();
    store.insert(&m2).await.unwrap();
    (m1, m2)
}

async fn post_json(app: &axum::Router, uri: &str, body: Value) -> (StatusCode, Value) {
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = res.status();
    (status, json_body(res).await)
}

#[tokio::test]
async fn analyze_persist_list_confirm_duplicate_and_explicit_archive_routes_work() {
    let (app, store) = build_review_app();
    let (m1, m2) = seed_berlin_pair(&store).await;

    // 1. Analyze with persist_reviews=true creates one pending review without modifying either memory.
    let (a_status, a_json) = post_json(
        &app,
        "/api/v1/memories/analyze",
        json!({
            "memory_id": m1.id.as_uuid(),
            "persist_reviews": true,
            "reviewer_label": "ci-check"
        }),
    )
    .await;
    assert_eq!(a_status, StatusCode::OK);
    assert_eq!(a_json["persisted_reviews"].as_array().unwrap().len(), 1);
    let rev_id = a_json["persisted_reviews"][0]["review"]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    // 2. Confirm duplicate via /resolve: creates relationship, keeps BOTH active!
    let (r_status, r_json) = post_json(
        &app,
        &format!("/api/v1/memories/reviews/{rev_id}/resolve"),
        json!({
            "decision": "confirmed_duplicate",
            "canonical_memory_id": m1.id.as_uuid(),
            "reason": "Identical city assertion"
        }),
    )
    .await;
    assert_eq!(r_status, StatusCode::OK);
    let relationship_id = r_json["relationship"]["id"].as_str().unwrap().to_owned();
    assert_eq!(
        store
            .find_by_id(m2.id)
            .await
            .unwrap()
            .unwrap()
            .lifecycle_status,
        MemoryLifecycleStatus::Active
    );

    // 3. Explicit separate archive on relationship archives m2 only.
    let (arch_status, _) = post_json(
        &app,
        &format!("/api/v1/memories/duplicates/{relationship_id}/archive"),
        json!({"reason": "Cleanup redundant"}),
    )
    .await;
    assert_eq!(arch_status, StatusCode::OK);
    assert_eq!(
        store
            .find_by_id(m1.id)
            .await
            .unwrap()
            .unwrap()
            .lifecycle_status,
        MemoryLifecycleStatus::Active
    );
    assert_eq!(
        store
            .find_by_id(m2.id)
            .await
            .unwrap()
            .unwrap()
            .lifecycle_status,
        MemoryLifecycleStatus::Archived
    );

    // 4. Relationships endpoint works.
    let rels_res = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!(
                    "/api/v1/memories/{}/relationships",
                    m1.id.as_uuid()
                ))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rels_res.status(), StatusCode::OK);
}

#[tokio::test]
async fn openapi_spec_exposes_all_review_endpoints() {
    let (app, _) = build_review_app();
    let spec_res = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/openapi.json")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let spec_json = json_body(spec_res).await;
    for path in [
        "/api/v1/memories/reviews",
        "/api/v1/memories/reviews/rescan",
        "/api/v1/memories/reviews/{review_id}",
        "/api/v1/memories/reviews/{review_id}/resolve",
        "/api/v1/memories/duplicates",
        "/api/v1/memories/duplicates/{relationship_id}/archive",
        "/api/v1/memories/{id}/relationships",
    ] {
        assert!(spec_json["paths"][path].is_object(), "missing {path}");
    }
}

#[tokio::test]
async fn dismissal_requires_reason_and_unauthenticated_actor_label_cannot_forge_trust() {
    let (app, store) = build_review_app();
    let m1 = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "I use Rust for backend.".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.8,
        confidence: 0.9,
        metadata: json!({}),
    })
    .unwrap();
    let m2 = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "I use Python for ML.".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.8,
        confidence: 0.9,
        metadata: json!({}),
    })
    .unwrap();
    store.insert(&m1).await.unwrap();
    store.insert(&m2).await.unwrap();

    let create_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/memories/reviews")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "target_memory_id": m1.id.as_uuid(),
                        "candidate_memory_id": m2.id.as_uuid()
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(create_res.status(), StatusCode::CREATED);
    let rev_id = json_body(create_res).await["review"]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Missing reason -> 400 Bad Request
    let bad_dismiss = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/v1/memories/reviews/{rev_id}/resolve"))
                .header("content-type", "application/json")
                .body(Body::from(json!({ "decision": "dismissed" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_dismiss.status(), StatusCode::BAD_REQUEST);

    // Valid dismissal coerces actor_kind = local_dev_reviewer
    let ok_dismiss = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/v1/memories/reviews/{rev_id}/resolve"))
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "decision": "dismissed",
                        "reason": "Different domains",
                        "reviewer_label": "claiming-admin"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_dismiss.status(), StatusCode::OK);
    let body = json_body(ok_dismiss).await;
    assert_eq!(body["review"]["actor_kind"], "local_dev_reviewer");
}
