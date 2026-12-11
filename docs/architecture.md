# SALLAVI System Architecture (Milestones 01–02)

## Vision & Principles

**SALLAVI** is a modular, local-first Personal AI Agent infrastructure designed for long-term persistent memory, hybrid RAG, MCP integration, Skills, Harness governance, and autonomous task execution.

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

### Transactional Outbox Bridge

- Every `memory.created` and `memory.deleted` mutation writes an event to `outbox_events` in the **same PostgreSQL transaction** as the `memories` table change.
- If AI extraction fails or any database insert fails, the transaction rolls back cleanly with zero partial writes.
- `OutboxRepository` (`PgOutboxRepository`) provides `create_event`, `fetch_pending` (`FOR UPDATE SKIP LOCKED`), `mark_processed`, and `record_failure` with retry scheduling for Milestone 03 indexing workers.

## Dual-Store Memory Authority

- **PostgreSQL** is the authoritative system of record for structured memory entries, sources, and outbox events.
- **Qdrant** will index vectors from outbox events in Milestone 03+, always referencing authoritative Postgres UUIDs.
