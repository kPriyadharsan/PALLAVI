use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use pallavi_api::build_router;
use pallavi_api::state::{AppState, MemoryServices};
use pallavi_application::{
    ApplicationError, ArchiveMemoryUseCase, CheckReadinessUseCase, CreateManualMemoryUseCase,
    CreateMemoryVersionUseCase, DeferredVersionIdempotency, DeleteMemoryUseCase,
    DependencyCheckResult, DependencyHealthState, DependencyProbe, ExtractionCandidateDto,
    ExtractionHealth, ExtractionProvider, ExtractionRequest, ExtractionResponse,
    GetIngestionHealthUseCase, GetMemoryHistoryUseCase, GetMemoryUseCase, IdempotencyBeginOutcome,
    IdempotencyCompletion, IdempotencyLease, IdempotencyStore, IngestMemoryUseCase,
    ListMemoriesQuery, ListMemoriesUseCase, MemoryArchiveTransition, MemoryPage, MemoryRepository,
    MemoryVersionTransition, TransactionalMemoryStore,
};
use pallavi_domain::{
    DEFAULT_MAX_DOCUMENT_BYTES, DomainError, MemoryId, MemoryLifecycleStatus, MemoryRecord,
    MemorySource, MemorySourceId, MemoryType, NewMemoryRecord, NewVersionInput, OutboxEvent,
    OutboxEventType,
};
use pallavi_infrastructure::CorsConfig;
use serde_json::{Value, json};
use tower::ServiceExt;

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

#[derive(Default)]
struct InMemoryMemoryStore {
    sources: Mutex<HashMap<MemorySourceId, MemorySource>>,
    records: Mutex<HashMap<MemoryId, MemoryRecord>>,
    outbox: Mutex<Vec<OutboxEvent>>,
    idempotency: Option<Arc<InMemoryIdempotencyStore>>,
}

#[derive(Clone)]
enum IdemEntry {
    InProgress {
        request_hash: String,
        owner_id: String,
        fencing_token: i64,
        lease_expires_at: Instant,
    },
    Completed {
        request_hash: String,
        status_code: u16,
        response_body: Value,
    },
    Failed {
        request_hash: String,
        fencing_token: i64,
    },
}

#[derive(Default)]
struct InMemoryIdempotencyStore {
    entries: Mutex<HashMap<(String, String), IdemEntry>>,
}

impl InMemoryIdempotencyStore {
    fn complete_in_tx(&self, completion: &IdempotencyCompletion) -> Result<(), ApplicationError> {
        let mut guard = self.entries.lock().unwrap();
        let map_key = (
            completion.lease.endpoint.clone(),
            completion.lease.key.clone(),
        );
        match guard.get(&map_key).cloned() {
            Some(IdemEntry::InProgress {
                request_hash,
                owner_id,
                fencing_token,
                lease_expires_at,
            }) if owner_id == completion.lease.owner_id
                && fencing_token == completion.lease.fencing_token
                && lease_expires_at > Instant::now() =>
            {
                guard.insert(
                    map_key,
                    IdemEntry::Completed {
                        request_hash,
                        status_code: completion.status_code,
                        response_body: completion.response_body.clone(),
                    },
                );
                Ok(())
            }
            _ => Err(ApplicationError::IdempotencyConflict(
                "idempotency lease expired or superseded by another worker".to_owned(),
            )),
        }
    }

    fn insert_lease(
        guard: &mut HashMap<(String, String), IdemEntry>,
        endpoint: &str,
        key: &str,
        request_hash: &str,
        owner_id: &str,
        fencing_token: i64,
        lease_expires_at: Instant,
    ) -> IdempotencyBeginOutcome {
        let lease = IdempotencyLease {
            endpoint: endpoint.to_owned(),
            key: key.to_owned(),
            owner_id: owner_id.to_owned(),
            fencing_token,
        };
        guard.insert(
            (endpoint.to_owned(), key.to_owned()),
            IdemEntry::InProgress {
                request_hash: request_hash.to_owned(),
                owner_id: owner_id.to_owned(),
                fencing_token,
                lease_expires_at,
            },
        );
        IdempotencyBeginOutcome::Acquired(lease)
    }
}

#[async_trait]
impl IdempotencyStore for InMemoryIdempotencyStore {
    async fn begin_request(
        &self,
        endpoint: &str,
        key: &str,
        request_hash: &str,
        owner_id: &str,
        lease_duration: Duration,
    ) -> Result<IdempotencyBeginOutcome, ApplicationError> {
        let mut guard = self.entries.lock().unwrap();
        let map_key = (endpoint.to_owned(), key.to_owned());
        let now = Instant::now();
        let new_expires_at = now + lease_duration;
        match guard.get(&map_key).cloned() {
            None => Ok(Self::insert_lease(
                &mut guard,
                endpoint,
                key,
                request_hash,
                owner_id,
                1,
                new_expires_at,
            )),
            Some(IdemEntry::InProgress {
                request_hash: existing,
                fencing_token,
                lease_expires_at,
                ..
            }) => {
                if existing != request_hash {
                    return Err(ApplicationError::IdempotencyConflict(
                        "Idempotency-Key was already used with a different request payload"
                            .to_owned(),
                    ));
                }
                if lease_expires_at > now {
                    return Err(ApplicationError::IdempotencyConflict(
                        "request with this Idempotency-Key is currently in progress".to_owned(),
                    ));
                }
                Ok(Self::insert_lease(
                    &mut guard,
                    endpoint,
                    key,
                    request_hash,
                    owner_id,
                    fencing_token + 1,
                    new_expires_at,
                ))
            }
            Some(IdemEntry::Completed {
                request_hash: existing,
                status_code,
                response_body,
            }) => {
                if existing != request_hash {
                    return Err(ApplicationError::IdempotencyConflict(
                        "Idempotency-Key was already used with a different request payload"
                            .to_owned(),
                    ));
                }
                Ok(IdempotencyBeginOutcome::Completed {
                    status_code,
                    response_body,
                })
            }
            Some(IdemEntry::Failed {
                request_hash: existing,
                fencing_token,
            }) => {
                if existing != request_hash {
                    return Err(ApplicationError::IdempotencyConflict(
                        "Idempotency-Key was already used with a different request payload"
                            .to_owned(),
                    ));
                }
                Ok(Self::insert_lease(
                    &mut guard,
                    endpoint,
                    key,
                    request_hash,
                    owner_id,
                    fencing_token + 1,
                    new_expires_at,
                ))
            }
        }
    }

    async fn fail_request(&self, lease: &IdempotencyLease) -> Result<(), ApplicationError> {
        let mut guard = self.entries.lock().unwrap();
        let map_key = (lease.endpoint.clone(), lease.key.clone());
        if let Some(IdemEntry::InProgress {
            request_hash,
            owner_id,
            fencing_token,
            ..
        }) = guard.get(&map_key).cloned()
            && owner_id == lease.owner_id
            && fencing_token == lease.fencing_token
        {
            guard.insert(
                map_key,
                IdemEntry::Failed {
                    request_hash,
                    fencing_token,
                },
            );
        }
        Ok(())
    }
}

#[async_trait]
impl MemoryRepository for InMemoryMemoryStore {
    async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationError> {
        self.records
            .lock()
            .unwrap()
            .insert(memory.id, memory.clone());
        Ok(())
    }

    async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError> {
        Ok(self.records.lock().unwrap().get(&id).cloned())
    }

    async fn list_recent(
        &self,
        memory_type: Option<MemoryType>,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        Ok(self
            .list_page(ListMemoriesQuery {
                memory_type,
                lifecycle_status: None,
                include_historical: false,
                limit,
                offset,
            })
            .await?
            .items)
    }

    async fn list_page(&self, query: ListMemoriesQuery) -> Result<MemoryPage, ApplicationError> {
        let guard = self.records.lock().unwrap();
        let mut items: Vec<MemoryRecord> = guard
            .values()
            .filter(|m| query.memory_type.is_none_or(|t| m.memory_type == t))
            .filter(|m| {
                if let Some(status) = query.lifecycle_status {
                    m.lifecycle_status == status
                } else if query.include_historical {
                    true
                } else {
                    m.is_active()
                }
            })
            .cloned()
            .collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.created_at));
        let total = items.len() as u64;
        let paged = items
            .into_iter()
            .skip(query.offset as usize)
            .take(query.limit as usize)
            .collect();
        Ok(MemoryPage {
            items: paged,
            total,
            limit: query.limit,
            offset: query.offset,
        })
    }

    async fn find_history_by_memory_id(
        &self,
        id: MemoryId,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        let guard = self.records.lock().unwrap();
        let Some(target) = guard.get(&id) else {
            return Ok(Vec::new());
        };
        let lineage = target.lineage_id;
        let mut versions: Vec<MemoryRecord> = guard
            .values()
            .filter(|r| r.lineage_id == lineage)
            .cloned()
            .collect();
        versions.sort_by_key(|v| (v.version, v.recorded_at));
        Ok(versions)
    }

    async fn delete(&self, id: MemoryId) -> Result<bool, ApplicationError> {
        Ok(self.records.lock().unwrap().remove(&id).is_some())
    }
}

#[async_trait]
impl TransactionalMemoryStore for InMemoryMemoryStore {
    async fn save_manual_memory(
        &self,
        source: Option<&MemorySource>,
        memory: &MemoryRecord,
        event: &OutboxEvent,
        idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationError> {
        if let (Some(idem_store), Some(completion)) = (&self.idempotency, idempotency) {
            idem_store.complete_in_tx(completion)?;
        }
        if let Some(src) = source {
            self.sources.lock().unwrap().insert(src.id, src.clone());
        }
        self.records
            .lock()
            .unwrap()
            .insert(memory.id, memory.clone());
        self.outbox.lock().unwrap().push(event.clone());
        Ok(())
    }

    async fn save_ingested_batch(
        &self,
        source: &MemorySource,
        memories: &[MemoryRecord],
        events: &[OutboxEvent],
        idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationError> {
        if let (Some(idem_store), Some(completion)) = (&self.idempotency, idempotency) {
            idem_store.complete_in_tx(completion)?;
        }
        self.sources
            .lock()
            .unwrap()
            .insert(source.id, source.clone());
        let mut records = self.records.lock().unwrap();
        for mem in memories {
            records.insert(mem.id, mem.clone());
        }
        self.outbox.lock().unwrap().extend(events.iter().cloned());
        Ok(())
    }

    async fn create_memory_version(
        &self,
        target_memory_id: MemoryId,
        new_source: Option<&MemorySource>,
        version_input: &NewVersionInput,
        idempotency: Option<DeferredVersionIdempotency>,
    ) -> Result<MemoryVersionTransition, ApplicationError> {
        let mut records = self.records.lock().unwrap();
        let mut old = records.get(&target_memory_id).cloned().ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: target_memory_id.to_string(),
            })
        })?;
        if !old.is_active() {
            return Err(ApplicationError::from(DomainError::Conflict(format!(
                "memory {} is already '{}'",
                old.id,
                old.lifecycle_status.as_str()
            ))));
        }
        let new_ver = old.supersede_with_new_version(version_input.clone())?;
        let sup_ev = OutboxEvent::memory_superseded(
            old.id,
            old.source_id,
            new_ver.id,
            old.supersession_reason.as_deref(),
        );
        let cr_ev = OutboxEvent::memory_created(&new_ver);
        let transition = MemoryVersionTransition {
            superseded_memory: old.clone(),
            new_version: new_ver.clone(),
            outbox_event_ids: vec![sup_ev.id, cr_ev.id],
        };
        if let (Some(idem_store), Some(def)) = (&self.idempotency, idempotency) {
            let body = (def.format_body)(&transition)?;
            idem_store.complete_in_tx(&IdempotencyCompletion {
                lease: def.lease,
                status_code: def.status_code,
                response_body: body,
            })?;
        }
        if let Some(src) = new_source {
            self.sources.lock().unwrap().insert(src.id, src.clone());
        }
        records.insert(old.id, old);
        records.insert(new_ver.id, new_ver);
        self.outbox.lock().unwrap().extend([sup_ev, cr_ev]);
        Ok(transition)
    }

    async fn archive_memory_with_event(
        &self,
        memory_id: MemoryId,
    ) -> Result<Option<MemoryArchiveTransition>, ApplicationError> {
        let mut records = self.records.lock().unwrap();
        let Some(mut rec) = records.get(&memory_id).cloned() else {
            return Ok(None);
        };
        if rec.lifecycle_status == MemoryLifecycleStatus::Archived {
            return Ok(Some(MemoryArchiveTransition {
                archived_memory: rec,
                outbox_event_id: None,
                already_archived: true,
            }));
        }
        if rec.lifecycle_status == MemoryLifecycleStatus::Superseded {
            return Err(ApplicationError::from(DomainError::Conflict(
                "cannot archive superseded historical record".to_owned(),
            )));
        }
        rec.archive()?;
        let ev = OutboxEvent::memory_archived(rec.id, rec.source_id);
        records.insert(rec.id, rec.clone());
        self.outbox.lock().unwrap().push(ev.clone());
        Ok(Some(MemoryArchiveTransition {
            archived_memory: rec,
            outbox_event_id: Some(ev.id),
            already_archived: false,
        }))
    }

    async fn delete_memory_with_event(
        &self,
        memory_id: MemoryId,
        event: &OutboxEvent,
    ) -> Result<bool, ApplicationError> {
        let deleted = self.records.lock().unwrap().remove(&memory_id).is_some();
        if deleted {
            self.outbox.lock().unwrap().push(event.clone());
        }
        Ok(deleted)
    }
}

enum ExtractorBehavior {
    Deterministic,
    SlowDeterministic,
    Unconfigured,
    Timeout,
    InvalidUpstream,
}

struct MockExtractor(ExtractorBehavior);

#[async_trait]
impl ExtractionProvider for MockExtractor {
    async fn extract(
        &self,
        _request: ExtractionRequest,
    ) -> Result<ExtractionResponse, ApplicationError> {
        match self.0 {
            ExtractorBehavior::Deterministic => Ok(deterministic_extraction_response()),
            ExtractorBehavior::SlowDeterministic => {
                tokio::time::sleep(Duration::from_millis(80)).await;
                Ok(deterministic_extraction_response())
            }
            ExtractorBehavior::Unconfigured => Err(ApplicationError::ExtractionNotConfigured(
                "extraction provider is not configured".to_owned(),
            )),
            ExtractorBehavior::Timeout => Err(ApplicationError::ExtractionTimeout(
                "extraction timed out".to_owned(),
            )),
            ExtractorBehavior::InvalidUpstream => Err(ApplicationError::InvalidExtractionResponse(
                "malformed JSON".to_owned(),
            )),
        }
    }

    async fn health(&self) -> ExtractionHealth {
        match self.0 {
            ExtractorBehavior::Deterministic | ExtractorBehavior::SlowDeterministic => {
                ExtractionHealth {
                    configured: true,
                    available: true,
                    status: "reachable".to_owned(),
                    provider: Some("mock".to_owned()),
                    model: Some("mock-v1".to_owned()),
                    prompt_version: Some("v2".to_owned()),
                    detail: "ready".to_owned(),
                }
            }
            ExtractorBehavior::Unconfigured => ExtractionHealth {
                configured: false,
                available: false,
                status: "unconfigured".to_owned(),
                provider: None,
                model: None,
                prompt_version: Some("v2".to_owned()),
                detail: "not configured".to_owned(),
            },
            ExtractorBehavior::Timeout => ExtractionHealth {
                configured: true,
                available: false,
                status: "timeout".to_owned(),
                provider: Some("mock".to_owned()),
                model: Some("mock-v1".to_owned()),
                prompt_version: Some("v2".to_owned()),
                detail: "upstream connectivity check timed out".to_owned(),
            },
            ExtractorBehavior::InvalidUpstream => ExtractionHealth {
                configured: true,
                available: false,
                status: "unreachable".to_owned(),
                provider: Some("mock".to_owned()),
                model: Some("mock-v1".to_owned()),
                prompt_version: Some("v2".to_owned()),
                detail: "upstream unreachable".to_owned(),
            },
        }
    }
}

fn deterministic_extraction_response() -> ExtractionResponse {
    ExtractionResponse {
        provider: "mock".to_owned(),
        model: "mock-v1".to_owned(),
        prompt_version: "v2".to_owned(),
        extracted_text_hash: None,
        candidates: vec![
            ExtractionCandidateDto {
                content: "User is learning Rust for PALLAVI.".to_owned(),
                memory_type: "preference".to_owned(),
                importance: 0.9,
                confidence: 0.95,
                entities: vec!["Rust".to_owned(), "PALLAVI".to_owned()],
                tags: vec!["programming".to_owned(), "project".to_owned()],
            },
            ExtractionCandidateDto {
                content: "User is learning   Rust for PALLAVI.".to_owned(),
                memory_type: "preference".to_owned(),
                importance: 0.7,
                confidence: 0.8,
                entities: vec![],
                tags: vec![],
            },
            ExtractionCandidateDto {
                content: "PALLAVI uses PostgreSQL for authoritative persistence.".to_owned(),
                memory_type: "fact".to_owned(),
                importance: 0.92,
                confidence: 0.98,
                entities: vec!["PostgreSQL".to_owned()],
                tags: vec!["database".to_owned()],
            },
        ],
    }
}

fn build_app_with_limit(
    behavior: ExtractorBehavior,
    max_document_bytes: usize,
) -> (axum::Router, Arc<InMemoryMemoryStore>) {
    let idem = Arc::new(InMemoryIdempotencyStore::default());
    let store = Arc::new(InMemoryMemoryStore {
        idempotency: Some(idem.clone()),
        ..Default::default()
    });
    let extractor: Arc<dyn ExtractionProvider> = Arc::new(MockExtractor(behavior));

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
            max_document_bytes,
        )),
        get: Arc::new(GetMemoryUseCase::new(store.clone())),
        get_history: Arc::new(GetMemoryHistoryUseCase::new(store.clone())),
        list: Arc::new(ListMemoriesUseCase::new(store.clone())),
        archive: Arc::new(ArchiveMemoryUseCase::new(store.clone())),
        delete: Arc::new(DeleteMemoryUseCase::new(store.clone(), store.clone())),
        ingestion_health: Arc::new(GetIngestionHealthUseCase::new(extractor)),
        idempotency: Some(idem),
        max_document_bytes,
    };

    let state = AppState::with_memory_services(readiness, memory_services);
    let cors = CorsConfig {
        allowed_origins: vec!["http://localhost:3000".to_owned()],
    };
    let router = build_router(state, &cors, Duration::from_secs(5)).expect("router builds");
    (router, store)
}

fn build_app(behavior: ExtractorBehavior) -> (axum::Router, Arc<InMemoryMemoryStore>) {
    build_app_with_limit(behavior, DEFAULT_MAX_DOCUMENT_BYTES)
}

async fn json_body(response: axum::response::Response) -> Value {
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn json_request(method: Method, uri: &str, payload: &Value) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap()
}

fn json_request_with_idempotency(
    method: Method,
    uri: &str,
    payload: &Value,
    key: &str,
) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .header("idempotency-key", key)
        .body(Body::from(payload.to_string()))
        .unwrap()
}

#[tokio::test]
async fn manual_create_get_list_and_delete_workflow() {
    let (app, store) = build_app(ExtractorBehavior::Unconfigured);

    let create_res = app
        .clone()
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories",
            &json!({
                "memory_type": "preference",
                "content": "User prefers Rust for PALLAVI core services.",
                "source_type": "manual",
                "source_title": "Core preference",
                "importance": 0.9,
                "confidence": 1.0
            }),
        ))
        .await
        .unwrap();
    assert_eq!(create_res.status(), StatusCode::CREATED);
    let created = json_body(create_res).await;
    let memory_id = created["memory"]["id"].as_str().unwrap().to_owned();
    assert_eq!(created["memory"]["memory_type"], "preference");

    let get_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/api/v1/memories/{memory_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(get_res.status(), StatusCode::OK);
    let fetched = json_body(get_res).await;
    assert_eq!(fetched["id"], memory_id);

    let list_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/memories?memory_type=preference&limit=10&offset=0")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(list_res.status(), StatusCode::OK);
    let listed = json_body(list_res).await;
    assert_eq!(listed["total"], 1);
    assert_eq!(listed["items"][0]["id"], memory_id);

    let del_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri(format!("/api/v1/memories/{memory_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_res.status(), StatusCode::OK);
    let del_json = json_body(del_res).await;
    assert_eq!(del_json["deleted"], true);

    {
        let outbox = store.outbox.lock().unwrap();
        assert_eq!(outbox.len(), 2);
        assert_eq!(outbox[0].event_type, OutboxEventType::MemoryCreated);
        assert_eq!(outbox[1].event_type, OutboxEventType::MemoryDeleted);
    }

    let missing_res = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/api/v1/memories/{memory_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_res.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn ingest_memories_extracts_deduplicates_and_persists_with_source() {
    let (app, store) = build_app(ExtractorBehavior::Deterministic);

    let res = app
        .clone()
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({
                "content": "I am learning Rust and want to use it in PALLAVI.",
                "source_type": "manual",
                "source_title": "Rust learning goals"
            }),
        ))
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::CREATED);
    let body = json_body(res).await;
    assert_eq!(body["duplicates_removed"], 1);
    assert_eq!(body["memories"].as_array().unwrap().len(), 2);
    assert_eq!(body["outbox_event_ids"].as_array().unwrap().len(), 2);
    assert_eq!(body["extraction_provider"], "mock");
    assert_eq!(body["prompt_version"], "v2");

    let source_id = body["source_id"].as_str().unwrap();
    for mem in body["memories"].as_array().unwrap() {
        assert_eq!(mem["source_id"], source_id);
    }
    assert_eq!(store.sources.lock().unwrap().len(), 1);
    assert_eq!(store.records.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn repeated_idempotency_key_returns_cached_result_without_duplicates() {
    let (app, store) = build_app(ExtractorBehavior::Deterministic);
    let payload = json!({
        "content": "I am learning Rust for PALLAVI.",
        "source_type": "manual",
        "source_title": "Note"
    });

    let first = app
        .clone()
        .oneshot(json_request_with_idempotency(
            Method::POST,
            "/api/v1/memories/ingest",
            &payload,
            "req-key-001",
        ))
        .await
        .unwrap();
    assert_eq!(first.status(), StatusCode::CREATED);
    let first_body = json_body(first).await;

    let second = app
        .clone()
        .oneshot(json_request_with_idempotency(
            Method::POST,
            "/api/v1/memories/ingest",
            &payload,
            "req-key-001",
        ))
        .await
        .unwrap();
    assert_eq!(second.status(), StatusCode::CREATED);
    let second_body = json_body(second).await;
    assert_eq!(first_body, second_body);
    assert_eq!(store.records.lock().unwrap().len(), 2);
    assert_eq!(store.outbox.lock().unwrap().len(), 2);

    // Same key with a DIFFERENT payload must be rejected with 409 Conflict
    let conflict = app
        .clone()
        .oneshot(json_request_with_idempotency(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({ "content": "Different content", "source_type": "manual" }),
            "req-key-001",
        ))
        .await
        .unwrap();
    assert_eq!(conflict.status(), StatusCode::CONFLICT);

    // Different legitimate request with identical content is NOT globally deduplicated
    let distinct_req = app
        .oneshot(json_request_with_idempotency(
            Method::POST,
            "/api/v1/memories/ingest",
            &payload,
            "req-key-002",
        ))
        .await
        .unwrap();
    assert_eq!(distinct_req.status(), StatusCode::CREATED);
    assert_eq!(store.records.lock().unwrap().len(), 4);
}

#[tokio::test]
async fn concurrent_duplicate_requests_with_same_idempotency_key_prevent_double_writes() {
    let (app, store) = build_app(ExtractorBehavior::SlowDeterministic);
    let payload = json!({
        "content": "Concurrent ingestion request.",
        "source_type": "manual"
    });

    let req1 = json_request_with_idempotency(
        Method::POST,
        "/api/v1/memories/ingest",
        &payload,
        "concurrent-key-1",
    );
    let req2 = json_request_with_idempotency(
        Method::POST,
        "/api/v1/memories/ingest",
        &payload,
        "concurrent-key-1",
    );

    let (resp_first, resp_second) = tokio::join!(app.clone().oneshot(req1), app.oneshot(req2));
    let s1 = resp_first.unwrap().status();
    let s2 = resp_second.unwrap().status();

    assert!(
        (s1 == StatusCode::CREATED && s2 == StatusCode::CONFLICT)
            || (s1 == StatusCode::CONFLICT && s2 == StatusCode::CREATED),
        "expected one 201 and one 409 conflict, got {s1} and {s2}"
    );
    assert_eq!(store.records.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn enforces_configured_content_and_base64_limits_and_http_body_limit() {
    let (app, _store) = build_app_with_limit(ExtractorBehavior::Deterministic, 64);

    // Exact 64-byte text passes
    let ok_res = app
        .clone()
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({ "content": "a".repeat(64), "source_type": "manual" }),
        ))
        .await
        .unwrap();
    assert_eq!(ok_res.status(), StatusCode::CREATED);

    // 65-byte text fails with 400
    let over_text = app
        .clone()
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({ "content": "a".repeat(65), "source_type": "manual" }),
        ))
        .await
        .unwrap();
    assert_eq!(over_text.status(), StatusCode::BAD_REQUEST);

    // Oversized base64 document (65 raw bytes -> 88 base64 chars > 88? Wait: 64 bytes -> 88 b64 chars, 65 bytes -> 88 b64 chars or 67 bytes -> 92 b64 chars)
    let over_b64 = BASE64_STANDARD.encode(vec![b'x'; 67]);
    let b64_res = app
        .clone()
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({
                "document": {
                    "filename": "big.txt",
                    "content_type": "text/plain",
                    "content_base64": over_b64
                }
            }),
        ))
        .await
        .unwrap();
    assert_eq!(b64_res.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // Huge HTTP body exceeding DefaultBodyLimit (64-byte doc limit -> ~16 KiB HTTP cap) rejected before parsing
    let huge_body = json!({ "content": "x".repeat(32 * 1024), "source_type": "manual" });
    let huge_res = app
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &huge_body,
        ))
        .await
        .unwrap();
    assert_eq!(huge_res.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn ingest_markdown_document_and_reject_path_traversal() {
    let (app, _store) = build_app(ExtractorBehavior::Deterministic);

    let ok_res = app
        .clone()
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({
                "document": {
                    "filename": "notes.md",
                    "content_type": "text/markdown",
                    "content_text": "# Goals\nPALLAVI uses Rust."
                }
            }),
        ))
        .await
        .unwrap();
    assert_eq!(ok_res.status(), StatusCode::CREATED);

    let bad_path = app
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({
                "document": {
                    "filename": "../../etc/passwd.txt",
                    "content_type": "text/plain",
                    "content_text": "bad"
                }
            }),
        ))
        .await
        .unwrap();
    assert_eq!(bad_path.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn ingestion_errors_map_cleanly_without_partial_persistence() {
    let (unconfigured_app, unconfigured_store) = build_app(ExtractorBehavior::Unconfigured);
    let res_503 = unconfigured_app
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({ "content": "Hello", "source_type": "manual" }),
        ))
        .await
        .unwrap();
    assert_eq!(res_503.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(unconfigured_store.records.lock().unwrap().is_empty());

    let (timeout_app, timeout_store) = build_app(ExtractorBehavior::Timeout);
    let res_504 = timeout_app
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({ "content": "Hello", "source_type": "manual" }),
        ))
        .await
        .unwrap();
    assert_eq!(res_504.status(), StatusCode::GATEWAY_TIMEOUT);
    assert!(timeout_store.records.lock().unwrap().is_empty());

    let (bad_json_app, bad_json_store) = build_app(ExtractorBehavior::InvalidUpstream);
    let res_502 = bad_json_app
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({ "content": "Hello", "source_type": "manual" }),
        ))
        .await
        .unwrap();
    assert_eq!(res_502.status(), StatusCode::BAD_GATEWAY);
    assert!(bad_json_store.records.lock().unwrap().is_empty());
}

#[tokio::test]
async fn ingestion_health_and_openapi_include_milestone_02_routes() {
    let (app, _) = build_app(ExtractorBehavior::Deterministic);

    let health_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/ingestion/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_res.status(), StatusCode::OK);
    let health = json_body(health_res).await;
    assert_eq!(health["configured"], true);
    assert_eq!(health["available"], true);
    assert_eq!(health["status"], "reachable");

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
    assert_eq!(spec_res.status(), StatusCode::OK);
    let spec = json_body(spec_res).await;
    assert!(spec["paths"]["/api/v1/memories"].is_object());
    assert!(spec["paths"]["/api/v1/memories/ingest"].is_object());
    assert!(spec["paths"]["/api/v1/memories/{id}"].is_object());
    assert!(spec["paths"]["/api/v1/ingestion/health"].is_object());
}

#[tokio::test]
async fn idempotency_preserves_exact_json_numbers_and_rejects_stale_lease() {
    let (app, _store) = build_app(ExtractorBehavior::Unconfigured);
    let payload = json!({
        "memory_type": "preference",
        "content": "Prefer exact numeric serialization on replay.",
        "importance": 0.9,
        "confidence": 0.95
    });

    let res1 = app
        .clone()
        .oneshot(json_request_with_idempotency(
            Method::POST,
            "/api/v1/memories",
            &payload,
            "manual-precision-key",
        ))
        .await
        .unwrap();
    assert_eq!(res1.status(), StatusCode::CREATED);
    let body1 = json_body(res1).await;
    assert_eq!(body1["memory"]["importance"].to_string(), "0.9");
    assert_eq!(body1["memory"]["confidence"].to_string(), "0.95");

    let res2 = app
        .oneshot(json_request_with_idempotency(
            Method::POST,
            "/api/v1/memories",
            &payload,
            "manual-precision-key",
        ))
        .await
        .unwrap();
    assert_eq!(res2.status(), StatusCode::CREATED);
    let body2 = json_body(res2).await;
    assert_eq!(body2["memory"]["importance"].to_string(), "0.9");
    assert_eq!(body2["memory"]["confidence"].to_string(), "0.95");
    assert_eq!(body1, body2);

    // Verify fenced/stale lease rejection rolls back without persisting memory or outbox event.
    let idem = Arc::new(InMemoryIdempotencyStore::default());
    let fenced_store = Arc::new(InMemoryMemoryStore {
        idempotency: Some(idem.clone()),
        ..Default::default()
    });
    let IdempotencyBeginOutcome::Acquired(stale_lease) = idem
        .begin_request(
            "POST:/api/v1/memories",
            "fenced-key",
            "hash-a",
            "worker-1",
            Duration::from_millis(1),
        )
        .await
        .unwrap()
    else {
        panic!("expected acquired lease");
    };
    tokio::time::sleep(Duration::from_millis(20)).await;
    let IdempotencyBeginOutcome::Acquired(_fresh_lease) = idem
        .begin_request(
            "POST:/api/v1/memories",
            "fenced-key",
            "hash-a",
            "worker-2",
            Duration::from_secs(30),
        )
        .await
        .unwrap()
    else {
        panic!("expected recovery lease");
    };

    let stale_mem = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "Should never persist with stale lease".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.8,
        confidence: 0.9,
        metadata: json!({}),
    })
    .unwrap();
    let err = fenced_store
        .save_manual_memory(
            None,
            &stale_mem,
            &OutboxEvent::memory_created(&stale_mem),
            Some(&IdempotencyCompletion {
                lease: stale_lease,
                status_code: 201,
                response_body: json!({"status": "stale"}),
            }),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, ApplicationError::IdempotencyConflict(_)));
    assert!(fenced_store.records.lock().unwrap().is_empty());
    assert!(fenced_store.outbox.lock().unwrap().is_empty());
}

#[tokio::test]
async fn version_history_archive_and_temporal_routes_work_end_to_end() {
    let (app, store) = build_app(ExtractorBehavior::Unconfigured);

    let create_res = app
        .clone()
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories",
            &json!({
                "memory_type": "preference",
                "content": "I prefer Python for backend development.",
                "source_type": "manual",
                "valid_from": "2026-01-15T00:00:00Z"
            }),
        ))
        .await
        .unwrap();
    assert_eq!(create_res.status(), StatusCode::CREATED);
    let v1 = json_body(create_res).await["memory"].clone();
    let v1_id = v1["id"].as_str().unwrap().to_owned();
    assert_eq!(v1["lifecycle_status"], "active");
    assert_eq!(v1["version"], 1);

    let ver_payload = json!({
        "content": "I now prefer Rust for backend development.",
        "source_type": "manual",
        "valid_from": "2026-06-01T00:00:00Z",
        "old_valid_until": "2026-06-01T00:00:00Z",
        "supersession_reason": "Adopted Rust Edition 2024"
    });
    let update_req = Request::builder()
        .method(Method::POST)
        .uri(format!("/api/v1/memories/{v1_id}/versions"))
        .header("content-type", "application/json")
        .header("Idempotency-Key", "ver-update-key-1")
        .body(Body::from(ver_payload.to_string()))
        .unwrap();
    let ver_res = app.clone().oneshot(update_req).await.unwrap();
    assert_eq!(ver_res.status(), StatusCode::CREATED);
    let ver_json = json_body(ver_res).await;
    let v2_id = ver_json["new_version"]["id"].as_str().unwrap().to_owned();
    assert_eq!(
        ver_json["superseded_memory"]["lifecycle_status"],
        "superseded"
    );
    assert_eq!(ver_json["new_version"]["version"], 2);
    assert_eq!(ver_json["new_version"]["supersedes_memory_id"], v1_id);
    assert_eq!(ver_json["outbox_event_ids"].as_array().unwrap().len(), 2);

    // Same Idempotency-Key replays cached version response cleanly without conflict.
    let replay_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/v1/memories/{v1_id}/versions"))
                .header("content-type", "application/json")
                .header("Idempotency-Key", "ver-update-key-1")
                .body(Body::from(ver_payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(replay_res.status(), StatusCode::CREATED);
    assert_eq!(json_body(replay_res).await["new_version"]["id"], v2_id);

    // Cannot supersede already superseded v1 with a different key.
    let race_res = app
        .clone()
        .oneshot(json_request(
            Method::POST,
            &format!("/api/v1/memories/{v1_id}/versions"),
            &json!({ "content": "Conflicting branch" }),
        ))
        .await
        .unwrap();
    assert_eq!(race_res.status(), StatusCode::CONFLICT);

    assert_history_and_archive_flows(&app, &v1_id, &v2_id).await;
    assert_eq!(store.outbox.lock().unwrap().len(), 4);
}

async fn assert_history_and_archive_flows(app: &axum::Router, v1_id: &str, v2_id: &str) {
    let hist_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/api/v1/memories/{v1_id}/history"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(hist_res.status(), StatusCode::OK);
    let hist_json = json_body(hist_res).await;
    assert_eq!(hist_json["total_versions"], 2);
    assert_eq!(hist_json["current_active_memory"]["id"], v2_id);

    let arch_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/v1/memories/{v2_id}/archive"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(arch_res.status(), StatusCode::OK);
    assert_eq!(
        json_body(arch_res).await["memory"]["lifecycle_status"],
        "archived"
    );

    let list_active = json_body(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/api/v1/memories")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(list_active["total"], 0);

    let list_hist = json_body(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/api/v1/memories?include_historical=true")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(list_hist["total"], 2);
}
