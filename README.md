# PALLAVI

**PALLAVI** is a modular, local-first Personal AI Agent infrastructure engineered with a **Rust (Edition 2024)** core, a **Python 3.12+ FastAPI** AI/ML inference worker, **PostgreSQL** as the authoritative structured memory store, and **Qdrant** as the vector search index.

> **Repository:** <https://github.com/kPriyadharsan/PALLAVI>  
> **Current Phase:** Milestones 01–07.1 (Foundation, Ingestion, Crash Recovery, Semantic Retrieval, Reranking, Context Assembly, Temporal Lifecycle, Review/Consolidation, Security Harness & Durable Agent Runtime)  
> **Architecture Reference:** [docs/architecture.md](docs/architecture.md)  
> **Guides:** [Agent Harness](docs/agent_harness.md) | [Agent Runtime](docs/agent_runtime.md) | [Sessions & Runs](docs/agent_sessions_and_runs.md) | [Gemini Provider](docs/gemini_provider.md) | [SSE Streaming](docs/agent_streaming.md) | [Semantic Memory](docs/semantic_memory.md) | [Reranking](docs/reranking.md) | [Context Assembly](docs/context_assembly.md) | [Security](docs/security_architecture.md)

---

## Architecture Overview

| Layer / Service | Location | Responsibility |
| --- | --- | --- |
| **Domain** | [`crates/domain`](crates/domain) | Pure entities (`MemoryRecord`, `MemorySource`, `MemoryCandidate`, `OutboxEvent`, `ValidatedDocument`), validation rules, deduplication, and `DomainError`. Zero DB or HTTP dependencies. |
| **Application** | [`crates/application`](crates/application) | Repository ports, `OutboxRepository`, `TransactionalMemoryStore`, `ExtractionProvider`, `VectorStore`, and ingestion/CRUD use cases. |
| **Infrastructure** | [`crates/infrastructure`](crates/infrastructure) | Env config (with secret redaction), structured tracing, SQLx PostgreSQL stores & migrations, Qdrant gRPC adapter, and AI worker HTTP client. |
| **Rust API** | [`apps/api`](apps/api) | Axum HTTP server (`/api/v1/health/*`, `/api/v1/memories*`, `/api/v1/memories/{id}/versions`, `/api/v1/memories/{id}/history`, `/api/v1/memories/{id}/archive`, `/api/v1/memories/search`, `/api/v1/memories/context`, `/api/v1/memories/reindex`, `/api/v1/ingestion/health`, `/api/v1/indexing/health`), background outbox indexer, Tower middleware, and Utoipa OpenAPI/Swagger UI. |
| **Python AI Worker** | [`apps/ai-worker`](apps/ai-worker) | Independent FastAPI service with versioned extraction prompts (`llm/prompts/`), OpenAI-compatible structured JSON extraction, safe document text extraction (`txt`, `md`, text `pdf`), lazy `BAAI/bge-m3` embeddings (`/api/v1/embeddings`), and optional `BAAI/bge-reranker-v2-m3` reranking (`/api/v1/rerank`) under single-model RAM residency coordination. |
| **Migrations** | [`infrastructure/postgres/migrations`](infrastructure/postgres/migrations) | Authoritative SQLx migrations (`memory_sources`, `memories`, `outbox_events`, indexes, constraints, and triggers). |

---

## Prerequisites (Windows 11)

- **Docker Desktop for Windows** with the **WSL 2 backend** enabled
- **Rust** stable toolchain (1.88+ / Edition 2024; pinned via [`rust-toolchain.toml`](rust-toolchain.toml))
- **Visual Studio 2022 Build Tools** (MSVC linker for `x86_64-pc-windows-msvc`)
- **Python 3.12+**
- **Optional OpenAI-Compatible LLM Endpoint** *(required only for `POST /api/v1/memories/ingest`; manual `POST /api/v1/memories` works without any AI provider)*

---

## Quick Start (Windows 11 PowerShell + Docker Desktop WSL 2)

### 1. Install Docker Desktop & Configure WSL 2

1. Install **Docker Desktop for Windows** (or run `winget install Docker.DockerDesktop`) and reboot if prompted.
2. Ensure WSL 2 is installed (`wsl --install` or `wsl --update` in an elevated PowerShell).
3. Open **Docker Desktop -> Settings -> General** and enable **Use the WSL 2 based engine**.
4. Wait until Docker Desktop reports **Engine running**.

### 2. Clone & Create `.env`

```powershell
git clone https://github.com/kPriyadharsan/PALLAVI.git
cd PALLAVI
```

Run the Windows bootstrap script (recommended — creates `.env` from `.env.example` only if missing, generates strong local random secrets without printing them, validates Compose, starts PostgreSQL and Qdrant, and sets up `.venv`):

```powershell
.\scripts\setup-dev.ps1
```

Or copy manually without running the script:

```powershell
Copy-Item .env.example .env
```

If you copied manually, **you must set `POSTGRES_PASSWORD`** in `.env` before starting Docker Compose.

### 3. Configure Environment Variables

- **Required** (already populated by `.\scripts\setup-dev.ps1`):
  - `POSTGRES_USER` (default `pallavi` for new installs), `POSTGRES_DB` (default `pallavi_memory` for new installs), `POSTGRES_PASSWORD` (must be non-empty).
  - Leave `DATABASE_URL` commented out in local dev so Rust automatically derives it from `POSTGRES_*` without credential drift.
- **Internal vs. Public Security**:
  - `AI_WORKER_INTERNAL_TOKEN` protects **internal Rust-to-Python (`pallavi-api` -> `apps/ai-worker`)** calls and is verified using constant-time comparison. Outside local development (`PALLAVI_ENV=production` or `staging`), startup fails closed if it is unset.
  - Keep `API_HOST=127.0.0.1` and `AI_WORKER_HOST=127.0.0.1` for local development on loopback.
  - **Public Exposure Warning**: The Rust API does **not** yet implement client authentication or authorization. Never expose `pallavi-api` directly to public or untrusted networks without placing an authenticated gateway or auth layer in front of it.
- **Optional AI Extraction (`POST /api/v1/memories/ingest`)**:
  - `PALLAVI_EXTRACTION_PROVIDER=openai_compatible`
  - `PALLAVI_EXTRACTION_BASE_URL` (e.g., `http://127.0.0.1:11434/v1` for local Ollama or `https://api.openai.com/v1`)
  - `PALLAVI_EXTRACTION_API_KEY` (leave blank for local unauthenticated servers)
  - `PALLAVI_EXTRACTION_MODEL` (e.g., `qwen2.5:14b` or `gpt-4o-mini`)
  - `PALLAVI_EXTRACTION_TIMEOUT_SECS=30`

### 4. Start Docker Services & Verify PostgreSQL and Qdrant Health

*(Already run automatically if you used `.\scripts\setup-dev.ps1`.)*

```powershell
docker compose config --quiet
docker compose up -d --wait
docker compose ps
```

Verify both `pallavi-postgres` and `pallavi-qdrant` show status `Up (healthy)` in `docker compose ps`, and confirm Qdrant HTTP readiness:

```powershell
Invoke-RestMethod http://127.0.0.1:6333/readyz
```

### 5. Set Up Python Virtual Environment (If Skipped)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".\apps\ai-worker[dev]"
```

### 6. Run Database Migrations & Start Services

`pallavi-api` automatically applies SQLx migrations (`infrastructure/postgres/migrations/`) on startup when `RUN_MIGRATIONS_ON_STARTUP=true` (the default).

Option A — Start all services (Docker infra, Python AI Worker, and Rust Core API) without duplicates using the PowerShell launcher:

```powershell
.\scripts\start-dev.ps1
```

Option B — Open two PowerShell terminals at the repository root and run each service directly:

```powershell
# Terminal 1 — Rust Core API (applies SQLx migrations on startup)
cargo run -p pallavi-api
```

```powershell
# Terminal 2 — Python AI Worker
.\.venv\Scripts\python.exe -m uvicorn pallavi_ai_worker.main:app --app-dir apps/ai-worker/src --host 127.0.0.1 --port 8090
```

*(If running standalone API smoke checks without Docker, set `$env:RUN_MIGRATIONS_ON_STARTUP = "false"` before `cargo run -p pallavi-api`.)*

---

## API Endpoints & PowerShell Examples

### Health & OpenAPI Docs

- Rust Liveness: `GET http://127.0.0.1:8080/api/v1/health/live`
- Rust Readiness: `GET http://127.0.0.1:8080/api/v1/health/ready`
- Ingestion Health: `GET http://127.0.0.1:8080/api/v1/ingestion/health`
- Swagger UI: `http://127.0.0.1:8080/swagger-ui/`
- OpenAPI JSON: `http://127.0.0.1:8080/api/v1/openapi.json`
- Python AI Worker Docs: `http://127.0.0.1:8090/docs`

### Manual Memory Creation (Works Without AI Provider)

```powershell
$manualBody = @{
    memory_type  = "preference"
    content      = "User prefers Rust Edition 2024 for PALLAVI core services."
    source_type  = "manual"
    source_title = "Architecture preferences"
    importance   = 0.9
    confidence   = 1.0
    metadata     = @{ tags = @("rust", "architecture") }
} | ConvertTo-Json

$created = Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8080/api/v1/memories" `
    -ContentType "application/json" `
    -Body $manualBody

$created | ConvertTo-Json -Depth 5
```

### Intelligent Memory Ingestion (AI Extraction + Atomic Outbox)

```powershell
$ingestBody = @{
    content      = "I am learning Rust and want to use it as a major technology in PALLAVI."
    source_type  = "manual"
    source_title = "Rust learning goals"
} | ConvertTo-Json

$ingested = Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8080/api/v1/memories/ingest" `
    -ContentType "application/json" `
    -Body $ingestBody

$ingested | ConvertTo-Json -Depth 5
```

### Document Ingestion (Plain Text / Markdown / Text PDF)

```powershell
$docBody = @{
    source_type  = "document"
    source_title = "Project Notes"
    document     = @{
        filename     = "notes.md"
        content_type = "text/markdown"
        content_text = "# PALLAVI Notes`nPostgreSQL is the authoritative memory store."
    }
} | ConvertTo-Json -Depth 4

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8080/api/v1/memories/ingest" `
    -ContentType "application/json" `
    -Body $docBody
```

### Retrieve, List, and Delete Memories

```powershell
# List newest-first with optional memory_type filter
Invoke-RestMethod "http://127.0.0.1:8080/api/v1/memories?memory_type=preference&limit=20&offset=0"

# Retrieve single memory by UUID
Invoke-RestMethod "http://127.0.0.1:8080/api/v1/memories/$($created.memory.id)"

# Delete memory atomically (creates memory.deleted outbox event)
Invoke-RestMethod -Method Delete "http://127.0.0.1:8080/api/v1/memories/$($created.memory.id)"
```

---

## Reliability & Crash-Recovery Guarantees (Milestone 02.2)

- **Atomic Single-Transaction Persistence**: On `POST /api/v1/memories` and `POST /api/v1/memories/ingest`, `memory_sources`, `memories`, `outbox_events`, and `ingestion_requests` completion (with the exact JSON response) commit inside **one PostgreSQL transaction**. A crash before commit leaves no partial memory or completed idempotency record; a crash after commit replays the cached response verbatim.
- **Fenced Idempotency Leases**: Active requests hold an `owner_id`, `lease_expires_at`, and monotonically increasing `fencing_token`. Abandoned `in_progress` leases are safely taken over once expired, while late stale workers are rejected and rolled back before committing memories or outbox events.
- **Outbox Lease Recovery & Final-Attempt Dead-Lettering**: Workers claim events with `FOR UPDATE SKIP LOCKED` and must still own an unexpired lease (`locked_by` + `locked_until > NOW()`) to complete or fail an event. Expired `processing` leases with `attempts < max_attempts` recover to `failed` for retry; expired leases with `attempts >= max_attempts` transition to `dead_letter` with cleared lease fields and preserved `last_error`.
- **Architecture Details**: See [`docs/architecture.md`](docs/architecture.md).

---

## Semantic Memory & Hybrid Vector Retrieval (Milestone 03)

PALLAVI indexes PostgreSQL memories asynchronously into Qdrant using a hybrid representation (`dense` 1024-dim semantic vectors + `sparse` lexical weights) powered by **`BAAI/bge-m3`** in Python and **Reciprocal Rank Fusion (RRF)** in Rust.

- **PostgreSQL remains authoritative**: Search results always hydrate canonical `MemoryRecord` rows from PostgreSQL and ignore deleted/missing records.
- **No fake embeddings**: If `FlagEmbedding`/`torch` or `BAAI/bge-m3` weights are not installed, manual memory CRUD continues working and `GET /api/v1/indexing/health` / `GET http://127.0.0.1:8090/api/v1/embeddings/health` honestly report `not_installed`, `not_downloaded`, or `unconfigured`.
- **Learning Guide**: See [`docs/semantic_memory.md`](docs/semantic_memory.md) for a plain-language walkthrough of dense vs. sparse embeddings, BGE-M3, RRF, outbox indexing, and reindexing.

### Optional Local BGE-M3 Model Setup (CPU-First)

Ordinary development and offline tests do **not** require `BAAI/bge-m3` weights. When you are ready to enable real semantic embeddings on CPU (or CUDA GPU by setting `PALLAVI_EMBEDDING_DEVICE=cuda`):

```powershell
# 1. Install optional embedding dependencies into the existing .venv
.\.venv\Scripts\python.exe -m pip install -e "./apps/ai-worker[embeddings]"

# 2. Configure .env (default is CPU-first local BGE-M3)
# PALLAVI_EMBEDDING_PROVIDER=bge_m3
# PALLAVI_EMBEDDING_MODEL=BAAI/bge-m3
# PALLAVI_EMBEDDING_DEVICE=cpu
# PALLAVI_EMBEDDING_MODEL_PATH=   # optional local directory if pre-downloaded

# 3. Explicitly pre-download weights (approx. 2.2 GB) before starting the worker
.\.venv\Scripts\python.exe -c "from FlagEmbedding import BGEM3FlagModel; BGEM3FlagModel('BAAI/bge-m3', use_fp16=False)"
```

### Semantic Search, Reindex & Indexing Health Examples

```powershell
# Inspect combined Rust + Python + Qdrant + Outbox indexing health
Invoke-RestMethod "http://127.0.0.1:8080/api/v1/indexing/health"

# Hybrid semantic search (dense + sparse fused with RRF, hydrated from PostgreSQL)
$searchBody = @{
    query       = "What databases does PALLAVI use for memories and vectors?"
    limit       = 10
    memory_type = "fact"
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8080/api/v1/memories/search" `
    -ContentType "application/json" `
    -Body $searchBody

# Safe, resumable reindex (MissingOnly or Full, optional failed/dead_letter outbox requeue)
$reindexBody = @{
    mode                    = "missing_only"
    reprocess_failed_outbox = $true
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8080/api/v1/memories/reindex" `
    -ContentType "application/json" `
    -Body $reindexBody
```

---

## Cross-Encoder Reranking & Context Assembly (Milestone 04)

- **Optional Reranking (`BAAI/bge-reranker-v2-m3`)**: Refines M03 RRF shortlists via Python `POST /api/v1/rerank`. When unconfigured, unavailable, or out of memory, search and context assembly fall back cleanly to M03 RRF (`ranking_source: "hybrid_rrf_fallback"`) with no fabricated scores.
- **CPU-Safe Single-Model Residency**: On ~8 GB RAM systems, `PALLAVI_MODEL_RESIDENCY_POLICY=single` automatically unloads `BAAI/bge-m3` before loading `BAAI/bge-reranker-v2-m3` (and vice versa). See [`docs/reranking.md`](docs/reranking.md).
- **Token-Budget Context Assembly**: `POST /api/v1/memories/context` ranks candidates using relevance-gated priority scoring (`weight_relevance * relevance + relevance * (...)`), reserves system and query budgets, reports honest `estimated` vs `exact` token counts without conflating BGE-M3 tokens with future generation LLMs, and records non-destructive overlap suggestions. See [`docs/context_assembly.md`](docs/context_assembly.md).

```powershell
# Optional opt-in download for BAAI/bge-reranker-v2-m3 (~2.19 GB, CPU-only)
$env:HF_HOME = "E:/PALLAVI-model-cache/huggingface"
.\.venv\Scripts\python.exe -c "from FlagEmbedding import FlagReranker; FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=False, devices=['cpu'])"

# Assemble token-budget-bounded context for future agent reasoning
$ctxBody = @{
    query            = "Which technologies and databases power PALLAVI?"
    max_memories     = 10
    token_budget     = 2500
    enable_reranking = $true
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8080/api/v1/memories/context" `
    -ContentType "application/json" `
    -Body $ctxBody | ConvertTo-Json -Depth 6
```

---

## Duplicate & Conflict Analysis (Milestone 05.2)

- **Read-Only Detection**: `POST /api/v1/memories/analyze` identifies `exact_duplicate`, `semantic_duplicate`, `potential_duplicate`, `potential_conflict`, `historical_change`, `related_information`, `insufficient_evidence`, and `unrelated` candidates with explicit `evidence` and `temporal_relationship` without mutating, merging, or superseding records. See [`docs/memory_deduplication.md`](docs/memory_deduplication.md) and [`docs/memory_conflict_detection.md`](docs/memory_conflict_detection.md).

```powershell
# Analyze one stored memory for duplicates, overlaps, temporal evolution, or conflicts
$analyzeBody = @{
    memory_id          = "<existing-memory-uuid>"
    candidate_limit    = 10
    include_historical = $true
    enable_reranking   = $false
    persist_reviews    = $false
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8080/api/v1/memories/analyze" `
    -ContentType "application/json" `
    -Body $analyzeBody | ConvertTo-Json -Depth 6
```

---

## Persistent Memory Reviews & Controlled Consolidation (Milestone 05.3)

- **Auditable Review Lifecycle**: Record detected duplicate/conflict pairs (`POST /api/v1/memories/reviews` or `/memories/analyze` with `persist_reviews: true`), inspect pending items and append-only audit logs (`GET /api/v1/memories/reviews/{review_id}`), explicitly confirm duplicates, dismiss with reason, preserve compatible facts, create temporal versions, or run bounded stale-review rescans (`POST /api/v1/memories/reviews/rescan`). See [`docs/memory_review_workflow.md`](docs/memory_review_workflow.md) and [`docs/memory_consolidation_policy.md`](docs/memory_consolidation_policy.md).

```powershell
# 1. Confirm a duplicate relationship (preserves both active memories; never auto-archives)
Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8080/api/v1/memories/reviews/<review-uuid>/resolve" `
    -Headers @{ "Idempotency-Key" = "confirm-dup-001" } `
    -ContentType "application/json" `
    -Body (@{ decision = "confirmed_duplicate"; canonical_memory_id = "<canonical-uuid>"; reason = "Same preference" } | ConvertTo-Json)

# 2. Explicitly archive a confirmed redundant duplicate via its relationship UUID
Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8080/api/v1/memories/duplicates/<relationship-uuid>/archive" `
    -Headers @{ Authorization = "Bearer <token>"; "X-Approval-Id" = "<approval-uuid>" } `
    -ContentType "application/json" `
    -Body (@{ reason = "Redundant after canonical review" } | ConvertTo-Json)
```

---

## Security Harness, Authentication & Approvals (Milestone 06)

`PALLAVI` enables opaque bearer-token authentication, default-deny capability policies (`PolicyEngine`), transactional single-use human approvals (`X-Approval-Id`), and append-only audit logging (`security_audit_events`) by default (`PALLAVI_AUTH_ENABLED=true`):

```powershell
# 1. One-time idempotent Owner bootstrap (shows plaintext API token once; never written to .env)
.\scripts\bootstrap-owner.ps1

# 2. Inspect auth configuration & bootstrap state (secrets are never printed)
.\scripts\check-auth-health.ps1

# 3. Verify bearer authentication
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8080/api/v1/security/me" `
    -Headers @{ Authorization = "Bearer <owner-token>" }

# 4. Provision a restricted least-privilege agent identity & token
.\scripts\create-agent-credential.ps1 -AgentKey "agent-planner"

# 5. List principals or revoke a credential
.\scripts\list-principals.ps1
.\scripts\revoke-credential.ps1 -CredentialId "<credential-uuid>" -Reason "rotate after session"
```

See [`docs/security_architecture.md`](docs/security_architecture.md) and [`docs/approvals_and_policies.md`](docs/approvals_and_policies.md) for capability scopes, anti-TOCTOU approval workflows, and fail-closed production rules.

---

## Durable Agent Runtime & Streaming (Milestone 07.1)

PALLAVI hosts an integrated sequential Agent Runtime directly inside `pallavi-api` using independent principal-owned sessions, PostgreSQL persistence/checkpointing, and native Google Gemini SSE streaming. Configure your Gemini API key in your local untracked `.env` (never commit `.env`):

```env
PALLAVI_GEMINI_API_KEY=<your-gemini-api-key>
PALLAVI_GEMINI_MODEL=gemini-3.8-flash
PALLAVI_AGENT_MAX_CONCURRENT_RUNS=1
```

Inspect runtime health cleanly without exposing secrets:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/api/v1/agent/health
```

Run a complete authenticated PowerShell session + SSE turn (requires an owner/user Bearer token created via `pallavi-cli`):

```powershell
$headers = @{ Authorization = "Bearer $env:PALLAVI_TOKEN" }

# 1. Create an isolated session
$sess = Invoke-RestMethod -Method Post http://127.0.0.1:8080/api/v1/agent/sessions `
  -Headers $headers -ContentType "application/json" -Body '{"title":"Quick Check"}'

# 2. Enqueue sequential run (Idempotency-Key optional)
$runHeaders = @{ Authorization = "Bearer $env:PALLAVI_TOKEN"; "Idempotency-Key" = "turn-001" }
$runResp = Invoke-RestMethod -Method Post "http://127.0.0.1:8080/api/v1/agent/sessions/$($sess.id)/runs" `
  -Headers $runHeaders -ContentType "application/json" -Body '{"input":"What do you know about my workspace?"}'

# 3. Consume SSE stream (disconnecting does NOT cancel the run)
curl.exe -N -H "Authorization: Bearer $env:PALLAVI_TOKEN" "http://127.0.0.1:8080$($runResp.stream_url)"

# Or cancel explicitly / resume an interrupted run:
# Invoke-RestMethod -Method Post "http://127.0.0.1:8080/api/v1/agent/runs/$($runResp.run.id)/cancel" -Headers $headers
# Invoke-RestMethod -Method Post "http://127.0.0.1:8080/api/v1/agent/runs/$($runResp.run.id)/resume" -Headers $headers
```

Browser/frontend callers that pass `Authorization: Bearer <token>` and `Last-Event-ID` headers should use `fetch()` with `ReadableStream` rather than standard `EventSource` (see [`docs/agent_streaming.md`](docs/agent_streaming.md)).

---

## Verification & Tests

Run all formatting, Clippy, Rust unit/API tests, and Python tests:

```powershell
.\scripts\verify-all.ps1
```

Or run individually:

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
.\.venv\Scripts\python.exe -m ruff check apps/ai-worker tests
.\.venv\Scripts\python.exe -m pytest -v
```

Run isolated live PostgreSQL and Qdrant integration tests (requires running Docker Compose PostgreSQL/Qdrant and `PALLAVI_TEST_DATABASE_URL` in `.env`; **never** falls back to the development database):

```powershell
# 1. One-time creation of isolated test DB (pallavi_memory_test) and PALLAVI_TEST_DATABASE_URL in .env
.\scripts\setup-test-db.ps1

# 2. PostgreSQL ingestion, outbox leases & crash recovery tests (on PALLAVI_TEST_DATABASE_URL)
cargo test -p pallavi-infrastructure --test postgres_ingestion -- --ignored

# 3. Live PostgreSQL + Qdrant hybrid indexing, RRF search, reindex & deletion test (isolated DB + ephemeral pallavi_it_* Qdrant collection)
cargo test -p pallavi-infrastructure --test qdrant_semantic -- --ignored

# 4. Real BAAI/bge-m3 semantic test (isolated DB + ephemeral pallavi_real_bge_* collection; requires .[embeddings], local weights & running AI worker)
cargo test -p pallavi-infrastructure --test real_bge_m3 -- --ignored

# 5. Live M04 context assembly + reranking fallback test (isolated DB + ephemeral pallavi_it_m04_* collection)
cargo test -p pallavi-infrastructure --test context_reranking isolated_context_reranking_and_rrf_fallback -- --ignored

# 6. Optional real BAAI/bge-reranker-v2-m3 end-to-end test (requires downloaded reranker weights + running AI worker)
cargo test -p pallavi-infrastructure --test context_reranking real_bge_reranker_end_to_end -- --ignored

# 7. Live M05.1 temporal versioning, concurrent update & lifecycle outbox integration test (isolated DB + ephemeral pallavi_it_m05_* collection)
cargo test -p pallavi-infrastructure --test lifecycle_versioning -- --ignored

# 8. Live M05.2 duplicate & conflict detection tests (isolated DB + ephemeral Qdrant; includes optional real BGE-M3 suite)
cargo test -p pallavi-infrastructure --test duplicate_conflict_detection isolated_duplicate_and_conflict_detection_across_postgres_and_qdrant -- --ignored
cargo test -p pallavi-infrastructure --test duplicate_conflict_detection real_bge_m3_duplicate_and_conflict_analysis_end_to_end -- --ignored --nocapture

# 9. Live M05.3 persistent review, audit log, duplicate relationship & controlled archival suite (isolated DB + ephemeral pallavi_it_m053_* collection)
cargo test -p pallavi-infrastructure --test review_consolidation -- --ignored

# 10. Live M06 security harness, bootstrap, credential rotation/revocation, anti-TOCTOU approval & immutable audit trigger suite (isolated DB)
cargo test -p pallavi-infrastructure --test security_harness -- --ignored

# 11. Live M07.1 Agent Runtime session isolation, sequential Postgres locks, idempotency & crash/resume recovery (isolated DB)
cargo test -p pallavi-infrastructure --test agent_runtime -- --ignored

# 12. Optional external Gemini Developer API live smoke test (explicitly opted-in only when PALLAVI_AGENT_LIVE_GEMINI_TEST=true & key present)
cargo test -p pallavi-infrastructure --test agent_runtime live_gemini_smoke_test -- --ignored --nocapture
```

To run all unit + isolated integration checks together:

```powershell
.\scripts\verify-all.ps1 -IncludeIntegrationTests
```

If an older dev DB contains historical integration-test fixtures from before M03.1 isolation, inspect them safely in read-only dry-run mode (never deletes automatically or uses content heuristics alone):

```powershell
.\scripts\cleanup-dev-fixtures.ps1
```

---

## Stopping Services Safely (Preserving Data)

Stop containers without removing persistent named volumes (`postgres_data` and `qdrant_data`, backed by existing Docker storage volumes):

```powershell
# Pause/stop containers without removing them
docker compose stop

# Or stop and remove containers/networks while KEEPING persistent database volumes
docker compose down
```

*(Never pass `-v` / `--volumes` to `docker compose down` unless you intentionally want to wipe all local PostgreSQL and Qdrant data.)*

---

## Troubleshooting (Windows 11 & Docker Desktop)

- **`docker` command not recognized**: Install Docker Desktop, reopen PowerShell so `PATH` refreshes, or verify `C:\Program Files\Docker\Docker\resources\bin` / `%LOCALAPPDATA%\Programs\DockerDesktop\resources\bin` is in `PATH`.
- **Docker Desktop not running**: Open **Docker Desktop** from the Start menu, confirm **Use the WSL 2 based engine** is enabled in Settings, and wait until the bottom status bar shows **Engine running**.
- **`required variable POSTGRES_PASSWORD is missing a value`**: `.env` is missing or `POSTGRES_PASSWORD=` is blank. Run `.\scripts\setup-dev.ps1` or set `POSTGRES_PASSWORD` in `.env`.
- **PostgreSQL health-check failure**: Inspect logs with `docker compose logs postgres`. If you changed `POSTGRES_USER`, `POSTGRES_DB`, or `POSTGRES_PASSWORD` after first initialization, PostgreSQL keeps the original volume credentials — revert `.env` to match or intentionally reset the local volume.
- **Port conflicts (`5432`, `6333`, `6334`, `8080`, `8090`)**: Check what is listening with `Get-NetTCPConnection -LocalPort 5432,6333,6334,8080,8090 -ErrorAction SilentlyContinue` and stop the conflicting service or adjust the port in `.env`.
- **Database connection failures**: Verify `docker compose ps` shows `healthy`, confirm `POSTGRES_HOST=127.0.0.1` and `POSTGRES_PORT=5432` in `.env`, and ensure `DATABASE_URL` is either commented out or matches `POSTGRES_PASSWORD`.
- **Embedding model unavailable (`not_installed` / `not_downloaded`)**: Ordinary tests mock embeddings and do not download `BAAI/bge-m3`. To enable real local inference, install `.\.venv\Scripts\python.exe -m pip install -e "./apps/ai-worker[embeddings]"` and download the weights explicitly; manual memory CRUD still works without it.
- **Qdrant authentication / connection errors**: Ensure `docker compose up -d --wait` is healthy on `127.0.0.1:6333-6334`. If `QDRANT_API_KEY` is blank in `.env`, `docker-compose.yml` unsets `QDRANT__SERVICE__API_KEY` automatically inside the container so local unauthenticated gRPC/HTTP works cleanly.
