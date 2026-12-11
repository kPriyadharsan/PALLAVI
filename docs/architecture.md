# SALLAVI System Architecture (Milestone 01)

## Vision & Principles

**SALLAVI** is a modular, local-first Personal AI Agent infrastructure designed for long-term persistent memory, hybrid RAG, MCP integration, Skills, Harness governance, and autonomous task execution.

1. **Rust First-Class Core**: All core orchestration, HTTP API boundaries, domain rules, persistence adapters, and vector storage interfaces run in Rust (Edition 2024).
2. **Python AI Inference Worker**: `apps/ai-worker` (Python 3.12+ / FastAPI) is strictly scoped to ML/LLM model inference (embeddings, reranking, extraction) with lazy model initialization.
3. **Hexagonal / Clean Architecture**:
   - `crates/domain`: Pure domain entities (`MemoryRecord`, `MemorySource`), value objects, validation rules, and `DomainError`. Zero database, HTTP, or runtime dependencies.
   - `crates/application`: Repository ports (`MemoryRepository`, `MemorySourceRepository`), vector storage ports (`VectorStore`), embedding/reranking contracts, dependency probes, and use cases (`CheckReadinessUseCase`, `EnsureVectorCollectionUseCase`, `RegisterMemoryUseCase`, `GetMemoryUseCase`).
   - `crates/infrastructure`: Concrete adapters (`PgMemoryRepository`, `PgHealthProbe`, `QdrantVectorStore`, `QdrantHealthProbe`, `HttpAiWorkerClient`), env config with secret redaction, and structured tracing.
   - `apps/api`: Axum 0.8 HTTP server, `/api/v1/health/live`, `/api/v1/health/ready`, Tower middleware (request IDs, tracing, timeouts, restrictive CORS), and Utoipa OpenAPI/Swagger UI.
4. **Dual-Store Memory Authority**:
   - **PostgreSQL** is the authoritative system of record for structured memory entries and provenance.
   - **Qdrant** indexes 1024-dim dense vectors (`BAAI/bge-m3`) and sparse lexical vectors for hybrid retrieval, always pointing back to authoritative Postgres UUIDs.
5. **Decoupled Future Modules**:
   - Planned directories (`core/`, `agent/`, `memory/`, `knowledge/`, `tools/`, `mcp/`, `skills/`, `harness/`, `llm/`, `interfaces/`, `apps/cli/`) define clean monorepo boundaries so the future Agent layer never couples directly to RAG or storage internals.
