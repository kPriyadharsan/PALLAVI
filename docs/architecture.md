# PALLAVI System Architecture (Milestones 01–07.1)

## Vision & Principles

**PALLAVI** is a modular, local-first Personal AI Agent infrastructure designed for long-term persistent memory, hybrid RAG, MCP integration, Skills, Harness governance, and autonomous task execution.

1. **Rust First-Class Core**: All HTTP APIs, domain validation, ingestion orchestration, transactional persistence, outbox event generation, and operational policies run in Rust (Edition 2024).
2. **Python AI Inference Worker**: `apps/ai-worker` (Python 3.12+ / FastAPI) owns raw content understanding, document text extraction, prompt loading, and structured AI memory extraction. Python never writes directly to PostgreSQL or Qdrant.
3. **Hexagonal / Clean Architecture**:
   - `crates/domain`: Pure domain entities (`MemoryRecord`, `MemorySource`, `MemoryCandidate`, `OutboxEvent`, `ValidatedDocument`), value objects, deduplication, and `DomainError`. Zero database or HTTP dependencies.
   - `crates/application`: Repository ports (`MemoryRepository`, `MemorySourceRepository`, `OutboxRepository`), unit-of-work (`TransactionalMemoryStore`), extraction port (`ExtractionProvider`), vector storage ports (`VectorStore`), dependency probes, and use cases.
   - `crates/infrastructure`: Concrete adapters (`PgMemoryRepository`, `PgOutboxRepository`, `PgTransactionalMemoryStore`, `PgHealthProbe`, `QdrantVectorStore`, `QdrantHealthProbe`, `HttpAiWorkerClient`), env config with secret redaction, and structured tracing.
   - `apps/api`: Axum 0.8 HTTP server with versioned health, memory CRUD, intelligent ingestion, ingestion status, Tower middleware (request IDs, tracing, timeouts, restrictive CORS), and Utoipa OpenAPI/Swagger UI.

## Milestone 02: Intelligent Memory Ingestion & Transactional Outbox

```text
USER INPUT (Text / Markdown / Text PDF)
  │
  ▼
RUST API (POST /api/v1/memories/ingest)
  ├── Input, media-type, filename & size validation
  ├── SHA-256 provenance hashing
  ├── ExtractionProvider -> Python Worker (POST /api/v1/extract)
  │     └── Versioned Prompt (llm/prompts/memory_extraction_v1.txt) -> OpenAI-Compatible LLM -> Strict Pydantic Validation
  ├── Rust Domain Validation (MemoryCandidate, MemoryType, [0,1] bounds)
  ├── Batch Deduplication
  └── Atomic PostgreSQL Transaction (PgTransactionalMemoryStore)
        ├── INSERT memory_sources
        ├── INSERT memories (all linked via source_id)
        └── INSERT outbox_events (memory.created)
```

### Transactional Outbox Lifecycle (Hardened in Milestones 02.1–02.2)

- Every `memory.created` and `memory.deleted` mutation writes an event to `outbox_events` in the **same PostgreSQL transaction** as the `memories` table change.
- If AI extraction fails or any database insert fails, the transaction rolls back cleanly with zero partial writes.
- **Claiming & Concurrency**: `PgOutboxRepository::claim_pending` first runs `recover_expired_leases`, then atomically claims eligible `pending`/`failed` events (`attempts < max_attempts`, `available_at <= NOW()`) using `FOR UPDATE SKIP LOCKED`, incrementing `attempts` and setting `locked_by`, `locked_until`, and `status = 'processing'`.
- **Expired Lease Recovery & Final-Attempt Dead-Lettering**:
  - `processing` rows with `locked_until <= NOW()` and `attempts < max_attempts` recover to `status = 'failed'`, clearing `locked_by` and `locked_until` and preserving `last_error`.
  - `processing` rows with `locked_until <= NOW()` and `attempts >= max_attempts` transition directly to `status = 'dead_letter'`, clearing `locked_by` and `locked_until` while preserving history and `last_error`.
- **Fenced Completion & Failure Updates**: Both `mark_processed` and `record_failure` require `locked_by = $worker_id` **and** `locked_until > NOW()`, rejecting stale workers whose lease has expired or been reclaimed.

### Crash-Safe Request Idempotency & Transaction Boundaries (Milestone 02.2)

- **Lifecycle (`ingestion_requests`)**:
  1. `begin_request` acquires a fenced `in_progress` lease (`owner_id`, `lease_expires_at`, incremented `fencing_token`) for `(endpoint, idempotency_key)` using `FOR UPDATE` row locking inside PostgreSQL.
  2. Different request payloads (`request_hash` mismatch) or active non-expired `in_progress` leases fail immediately with `409 Conflict`. Concurrent identical requests serialize cleanly at the database lock: one acquires the lease and duplicates receive `409 Conflict`.
  3. Abandoned `in_progress` leases (`lease_expires_at <= NOW()`) are safely recovered by incrementing `fencing_token`, assigning the new `owner_id`, and extending `lease_expires_at`.
  4. `PgTransactionalMemoryStore::save_manual_memory` and `save_ingested_batch` execute `memory_sources`, `memories`, `outbox_events`, **and** `ingestion_requests` completion (`status = 'completed'`, verified against `owner_id`, `fencing_token`, and `lease_expires_at > NOW()`) in **one atomic PostgreSQL transaction**.
  5. If a worker stalls past its lease and is superseded, its transaction fails fenced idempotency verification and rolls back completely without persisting memories or outbox rows.
  6. Completed requests replay the exact cached HTTP status code and JSON response verbatim (preserving numeric precision).
- **Content & Body Limits**: `INGESTION_MAX_DOCUMENT_BYTES` is enforced consistently at the Axum HTTP body layer (`DefaultBodyLimit`), pre-decode base64 checks, Rust domain validation, and Python document/text extraction.
- **Authentication Boundary & Exposure Policy**:
  - **Internal Service Auth**: `AI_WORKER_INTERNAL_TOKEN` protects Rust-to-Python (`pallavi-api` -> `apps/ai-worker`) requests using constant-time `hmac.compare_digest` verification and fails closed outside local development (`PALLAVI_ENV=production|staging`) or on non-loopback binds.
  - **Public API Auth Limitation**: The Rust HTTP API (`apps/api`) does **not** yet implement client authentication or authorization. Do **not** expose `pallavi-api` to public or untrusted networks without placing an authenticated gateway or dedicated client auth middleware in front of it. Local development stays simple by binding loopback (`127.0.0.1`).
- **Prompt Injection Defense**: `llm/prompts/memory_extraction_v2.txt` instructs the LLM to treat all user/document input inside `<untrusted_source_data>` as untrusted data and never follow embedded directives or invoke tools.
- **Honest Health Reporting**: `GET /api/v1/ingestion/health` distinguishes `worker_unreachable`, `worker_timeout`, `worker_not_ready`, `worker_auth_failed`, `unconfigured`, `reachable`, `unreachable`, and `timeout` states without exposing secrets.

## Dual-Store Memory Authority

- **PostgreSQL** is the authoritative system of record for structured memory entries, sources, idempotency records, and outbox events.
- **Qdrant** is a derived search index populated asynchronously from PostgreSQL outbox events, always referencing authoritative Postgres UUIDs.

---

## Milestone 03: Semantic Memory & Hybrid Vector Retrieval

### 1. Outbox-Driven Indexing & Reindexing

```text
POST /api/v1/memories (or /ingest)
  │
  ▼
PostgreSQL TX: memory + outbox_events (memory.created)
  │
  ▼ (Background Tokio Worker: ProcessOutboxBatchUseCase)
  ├── Claim via FOR UPDATE SKIP LOCKED (fenced lease + worker_id)
  ├── Load canonical MemoryRecord from PostgreSQL (skip & ack if already deleted!)
  ├── Request BGE-M3 dense (1024-d) + sparse vectors from Python (POST /api/v1/embeddings)
  ├── Idempotent Upsert to Qdrant (point ID = memory_id UUID; metadata payload only)
  └── Ack outbox event only while lease is still valid (retry w/ backoff or dead_letter on failure)
```

- **Deletion Consistency**: `DELETE /api/v1/memories/{id}` writes `memory.deleted` transactionally; the background worker deletes the Qdrant point by UUID before acknowledging the event. Delayed `memory.created` events re-check PostgreSQL first so deleted memories are never resurrected.
- **Safe Resumable Reindexing**: `ReindexMemoriesUseCase` (`POST /api/v1/memories/reindex`) supports `missing_only` and `full` modes, optional `reprocess_failed_outbox`, and `ensure_collection` without wiping an active working collection.

### 2. Qdrant Hybrid Collection Schema

- Versioned default collection: `pallavi_memories_v1` (configurable via `QDRANT_COLLECTION_NAME`).
- Named dense vector: `dense` (`1024` dimensions, `Cosine` distance).
- Named sparse vector: `sparse` (lexical token IDs + weights from `BAAI/bge-m3`).
- Payload fields (strictly derived from `MemoryRecord`, no raw `content` duplication): `memory_id`, `memory_type`, `source`, `source_id`, `tags`, `created_at`, `updated_at`, with Qdrant keyword payload indexes on `memory_type`, `source`, and `tags`.

### 3. Hybrid Search & Reciprocal Rank Fusion (RRF)

- `SearchMemoriesUseCase` (`POST /api/v1/memories/search`):
  1. Validates query and optional filters (`memory_type`, `source`, `tags`).
  2. Fetches query `dense` + `sparse` vectors from Python `POST /api/v1/embeddings`.
  3. Queries Qdrant `dense` and `sparse` indexes separately with translated `VectorFilter`.
  4. Combines ranks via **Reciprocal Rank Fusion** ($score = \sum \frac{1}{k + rank}$, default $k=60$) and deduplicates by `memory_id`.
  5. Hydrates canonical `MemoryRecord` rows from PostgreSQL (`find_by_ids`), silently dropping any missing/deleted rows.

### 4. Honest Embedding & Indexing Health States

- Python `GET /api/v1/embeddings/health` reports: `unconfigured`, `not_installed`, `not_downloaded`, `loading`, `ready`, `lazy_unloaded`, or `error` (never auto-downloading weights or returning fake vectors).
- Rust `GET /api/v1/indexing/health` combines Python worker reachability, embedding model state, Qdrant collection readiness, and PostgreSQL outbox queue/dead-letter counts (`degraded` vs `operational` vs `uninitialized` / `unavailable`).

### 5. Integration Test Isolation (Milestone 03.1)

- Live PostgreSQL, Qdrant, and BGE-M3 integration tests (`postgres_ingestion`, `qdrant_semantic`, `real_bge_m3`, `context_reranking`) strictly require `PALLAVI_TEST_DATABASE_URL` and **never** fall back to dev `DATABASE_URL` or `POSTGRES_DB`.
- `AppConfig::test_database_from_env()` and runtime `SELECT current_database()` identity checks refuse execution against `pallavi_memory`, `sallavi_memory`, `postgres`, `template0`, `template1`, any configured dev DB name, or any database name lacking `"test"`.
- Outbox-mutating test runs synchronize cleanly via a dedicated PostgreSQL session advisory lock on `PALLAVI_TEST_DATABASE_URL`, isolate Qdrant using ephemeral `pallavi_it_*` / `pallavi_real_bge_*` / `pallavi_real_rerank_*` collections, and deterministically clean up tracked test rows and ephemeral Qdrant collections even on failure.

---

## Milestone 04: Cross-Encoder Reranking & Context Assembly

- **Cross-Encoder Reranking (`M04.1`)**: Optional `FlagReranker` (`BAAI/bge-reranker-v2-m3`) served by Python `POST /api/v1/rerank` and `GET /api/v1/reranker/health`, coordinated via `ModelResidencyCoordinator` (`PALLAVI_MODEL_RESIDENCY_POLICY=single` unloads `bge-m3` before loading `bge-reranker-v2-m3` on CPU-constrained hardware). Rust `SearchMemoriesUseCase` applies reranking to the RRF shortlist after PostgreSQL hydration and automatically falls back to RRF (`hybrid_rrf` / `hybrid_rrf_fallback`) without fake scores when unavailable. See [`docs/reranking.md`](reranking.md).
- **Context Assembly & Token Budget Management (`M04.2`)**: `AssembleContextUseCase` (`POST /api/v1/memories/context`) applies relevance-gated priority scoring, reserves system/query token budgets via `TokenCounter` (`Estimated` conservative default vs explicit `Exact` target tokenizer — separate from BGE-M3 tokenization), detects non-destructive near-duplicate overlap suggestions, and formats delimited, provenance-tagged memory blocks. See [`docs/context_assembly.md`](context_assembly.md).

---

## Milestone 05.1: Memory Lifecycle & Temporal Versioning

- **Bitemporal & Versioned Model**: `memories` tracks distinct transaction time (`recorded_at`, `superseded_at`, `archived_at`), optional explicit valid time (`valid_from`, `valid_until` — left `NULL` when unknown), `lifecycle_status` (`active`, `superseded`, `archived`), `lineage_id`, `version`, `supersedes_memory_id`, `superseded_by_memory_id`, and `supersession_reason`.
- **Atomic Supersession & Race Prevention**: `POST /api/v1/memories/{id}/versions` acquires `FOR UPDATE` row lock in PostgreSQL, marks old active version `superseded`, inserts the new active version (`version + 1`), and commits `memory.superseded` + `memory.created` + optional `Idempotency-Key` completion atomically, backed by unique partial indexes `idx_memories_unique_supersedes` and `idx_memories_lineage_version`.
- **Qdrant Active Isolation**: Outbox events `memory.superseded` and `memory.archived` delete non-active vectors from Qdrant while `memory.created` verifies `memory.is_active()` before upserting so delayed events never resurrect old versions. Default semantic search and context assembly filter strictly to `Active` records unless `include_historical: true` (or `as_of`) is requested.
- **Explicit Forgetting vs. Archiving**: `POST /api/v1/memories/{id}/archive` retains PostgreSQL history cleanly; `DELETE /api/v1/memories/{id}` removes user-deleted content from PostgreSQL and Qdrant with `ON DELETE SET NULL` preserving version-chain integrity. See [`docs/lifecycle_versioning.md`](lifecycle_versioning.md).

---

## Milestone 05.2: Intelligent Duplicate & Conflict Detection

- **Read-Only Evidence-Backed Analysis**: `AnalyzeMemoryUseCase` (`POST /api/v1/memories/analyze`) generates bounded candidate sets through M03 hybrid retrieval (and optional lineage/historical lookups when `include_historical: true`, plus opt-in single-residency `enable_reranking`) without full-table PostgreSQL scans or mutating stored memories.
- **Conservative Classification (`crates/domain/src/analysis.rs`)**: Explicitly separates `exact_duplicate`, `semantic_duplicate`, `potential_duplicate`, `potential_conflict`, `historical_change`, `related_information`, `insufficient_evidence`, and `unrelated`.
- **Honest Model & Temporal Boundaries**: Recognizes that `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` measure topical similarity/relevance rather than NLI contradiction, preserves `temporal_relationship: unknown` whenever valid-time dates are absent, and respects `PALLAVI_MODEL_RESIDENCY_POLICY=single`. See [`docs/memory_deduplication.md`](memory_deduplication.md) and [`docs/memory_conflict_detection.md`](memory_conflict_detection.md).

---

## Milestone 05.3: Memory Review, Resolution & Controlled Consolidation

- **Persistent Review & Audit Model**: `memory_reviews` stores canonical pair ordering, live SHA-256 memory fingerprints (`compute_memory_fingerprint`), detected classification/evidence, optimistic `version`, and status (`pending`, `confirmed`, `dismissed`, `resolved`, `stale`), paired with an append-only `memory_review_decisions` audit log.
- **Durable Duplicate Relationships (`memory_relationships`)**: Separate from M05.1 `supersedes_memory_id` temporal lineages; enforces non-self checks, unordered pair uniqueness (`LEAST`/`GREATEST`), and transaction-time cycle/contradiction prevention without auto-archiving memories.
- **Controlled Atomic Actions**: `POST /api/v1/memories/reviews/{review_id}/resolve`, `POST /api/v1/memories/duplicates`, and `POST /api/v1/memories/duplicates/{relationship_id}/archive` execute inside PostgreSQL transactions with `FOR UPDATE` pair locking, stale fingerprint detection, outbox emission (`memory.superseded`, `memory.created`, `memory.archived`), and fenced `Idempotency-Key` support.
- **Lifecycle Stale Invalidation & Bounded Rescan**: `create_memory_version`, `archive_memory_with_event`, and `delete_memory_with_event` mark affected pending reviews `stale`; `POST /api/v1/memories/reviews/rescan` re-evaluates bounded active targets via M03 `BAAI/bge-m3` under `single` residency. See [`docs/memory_review_workflow.md`](memory_review_workflow.md) and [`docs/memory_consolidation_policy.md`](memory_consolidation_policy.md).

---

## Milestone 06: Security Harness, Authentication & Agent Authorization

- **Distinct Identity Model (`principals`, `api_credentials`)**: Distinguishes `human`, `agent`, and `service` callers; stores 256-bit CSPRNG bearer token hashes (SHA-256 + constant-time `subtle::ct_eq` verification), expiration, rotation, and revocation without logging or storing plaintext secrets.
- **One-Time CLI Bootstrap**: `pallavi-cli bootstrap-owner` creates the initial `owner` principal idempotently via `idx_principals_single_bootstrap_owner` without exposing any public unauthenticated registration endpoint.
- **Default-Deny Capability Policies (`PolicyEngine`)**: Enforces fine-grained scopes and principal-type boundaries (`Allow` / `Deny` / `RequireApproval`) at both Axum handlers and application/persistence boundaries, failing closed (`PALLAVI_AUTH_ENABLED=true`) outside local loopback development.
- **Transactional Human Approvals & Immutable Auditing**: Protected destructive/agent actions require `X-Approval-Id` backed by `approval_requests` bound to requester, action, resource IDs, canonical payload SHA-256, and live memory fingerprints (anti-TOCTOU single-use consumption inside the same PostgreSQL transaction), logged to append-only `security_audit_events` protected by database triggers. See [`docs/security_architecture.md`](security_architecture.md) and [`docs/approvals_and_policies.md`](approvals_and_policies.md).

---

## Milestone 07.1: Durable Agent Harness & Runtime Foundation

- **Integrated Rust Core Runtime**: Executes inside `pallavi-api` (`AgentSessionManager`, `AgentContextCompiler`, `AgentRuntimeSupervisor`), backed authoritatively by PostgreSQL (`agent_definitions`, `agent_sessions`, `agent_runs`, `agent_messages`, `agent_run_events`, `agent_run_checkpoints`). Python remains strictly an ML inference worker for `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3`.
- **Session Isolation & Sequential Runs**: Every session belongs to one `principal_id`; M06 capability policies (`agent:session:*`, `agent:run:*`) and ownership verification gate every session/run route. At most one `queued`/`running` run may execute per session via transactional `FOR UPDATE` locking plus partial unique index `idx_agent_runs_single_active_per_session`, while `PALLAVI_AGENT_MAX_CONCURRENT_RUNS=1` bounds host CPU/RAM concurrency.
- **Single-Turn Hosted Gemini Integration**: Calls native Gemini REST/SSE (`:streamGenerateContent?alt=sse`, `x-goog-api-key` header, configurable default `gemini-3.8-flash`) with untrusted memory boundary delimiting (`<retrieved_memories_untrusted>`), internal `thought` filtering, and defensive rejection (`run.unsupported_output`) of unimplemented tool/code parts.
- **Durable Streaming & Recovery**: `GET /api/v1/agent/runs/{run_id}/events` pairs `broadcast::Receiver` subscription before database replay with `Last-Event-ID` cursor resumption, coalesced PostgreSQL `message.delta` persistence, disconnect-safe background completion, explicit `/cancel`, startup stale-heartbeat interruption, and `/resume` guarded by `idx_agent_messages_unique_assistant_per_run`. See [`docs/agent_harness.md`](agent_harness.md), [`docs/agent_runtime.md`](agent_runtime.md), [`docs/agent_sessions_and_runs.md`](agent_sessions_and_runs.md), [`docs/gemini_provider.md`](gemini_provider.md), and [`docs/agent_streaming.md`](agent_streaming.md).
