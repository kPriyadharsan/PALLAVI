# SALLAVI

**SALLAVI** is a modular, local-first Personal AI Agent infrastructure engineered with a **Rust (Edition 2024)** core, a **Python 3.12+ FastAPI** AI/ML inference worker, **PostgreSQL** as the authoritative structured memory store, and **Qdrant** as the vector search index.

> **Repository:** <https://github.com/kPriyadharsan/SALLAVI>  
> **Current Phase:** Milestone 02 — Intelligent Memory Ingestion Engine  
> **Architecture Reference:** [docs/architecture.md](docs/architecture.md)

---

## Architecture Overview

| Layer / Service | Location | Responsibility |
| --- | --- | --- |
| **Domain** | [`crates/domain`](crates/domain) | Pure entities (`MemoryRecord`, `MemorySource`, `MemoryCandidate`, `OutboxEvent`, `ValidatedDocument`), validation rules, deduplication, and `DomainError`. Zero DB or HTTP dependencies. |
| **Application** | [`crates/application`](crates/application) | Repository ports, `OutboxRepository`, `TransactionalMemoryStore`, `ExtractionProvider`, `VectorStore`, and ingestion/CRUD use cases. |
| **Infrastructure** | [`crates/infrastructure`](crates/infrastructure) | Env config (with secret redaction), structured tracing, SQLx PostgreSQL stores & migrations, Qdrant gRPC adapter, and AI worker HTTP client. |
| **Rust API** | [`apps/api`](apps/api) | Axum HTTP server (`/api/v1/health/*`, `/api/v1/memories*`, `/api/v1/ingestion/health`), Tower middleware, centralized error handling, and Utoipa OpenAPI/Swagger UI. |
| **Python AI Worker** | [`apps/ai-worker`](apps/ai-worker) | Independent FastAPI service with versioned extraction prompts (`llm/prompts/`), OpenAI-compatible structured JSON extraction, and safe document text extraction (`txt`, `md`, text `pdf`). |
| **Migrations** | [`infrastructure/postgres/migrations`](infrastructure/postgres/migrations) | Authoritative SQLx migrations (`memory_sources`, `memories`, `outbox_events`, indexes, constraints, and triggers). |

---

## Prerequisites (Windows)

- **Rust** stable toolchain (1.88+ / Edition 2024; pinned via [`rust-toolchain.toml`](rust-toolchain.toml))
- **Visual Studio 2022 Build Tools** (MSVC linker for `x86_64-pc-windows-msvc`)
- **Python 3.12+**
- **Docker Desktop** *(required to run local PostgreSQL and Qdrant containers)*
- **Optional OpenAI-Compatible LLM Endpoint** *(required only for `POST /api/v1/memories/ingest`; manual `POST /api/v1/memories` works without any AI provider)*

---

## Quick Start (Windows PowerShell)

### 1. Clone & Configure Environment

```powershell
git clone https://github.com/kPriyadharsan/SALLAVI.git
cd SALLAVI
Copy-Item .env.example .env
```

- Edit `.env`:
  - Replace `POSTGRES_PASSWORD` (and the matching password inside `DATABASE_URL`).
  - **Internal vs. Public Security**:
    - `AI_WORKER_INTERNAL_TOKEN` protects **internal Rust-to-Python (`sallavi-api` -> `apps/ai-worker`)** calls and is verified using constant-time comparison. Outside local development (`SALLAVI_ENV=production` or `staging`), startup fails closed if it is unset.
    - Keep `API_HOST=127.0.0.1` and `AI_WORKER_HOST=127.0.0.1` for easy local development on loopback.
    - **Public Exposure Warning**: The Rust API does **not** yet implement client authentication or authorization. Never expose `sallavi-api` directly to public or untrusted networks without placing an authenticated gateway or auth layer in front of it.
  - For crash-safe request idempotency, clients may pass an `Idempotency-Key` header on `POST /api/v1/memories` and `POST /api/v1/memories/ingest`.
  - To enable AI extraction (`POST /api/v1/memories/ingest`), configure:
  - `SALLAVI_EXTRACTION_PROVIDER=openai_compatible`
  - `SALLAVI_EXTRACTION_BASE_URL` (e.g., `http://127.0.0.1:11434/v1` for local Ollama or `https://api.openai.com/v1`)
  - `SALLAVI_EXTRACTION_API_KEY` (leave blank for local unauthenticated servers)
  - `SALLAVI_EXTRACTION_MODEL` (e.g., `qwen2.5:14b` or `gpt-4o-mini`)
  - `SALLAVI_EXTRACTION_TIMEOUT_SECS=30`

### 2. Set Up Python Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".\apps\ai-worker[dev]"
```

### 3. Start PostgreSQL and Qdrant (Docker Compose)

```powershell
docker compose up -d
docker compose ps
```

### 4. Start the Rust Core API & Python AI Worker

Open two PowerShell terminals at the repository root:

```powershell
# Terminal 1 — Rust Core API (applies SQLx migrations on startup)
cargo run -p sallavi-api
```

```powershell
# Terminal 2 — Python AI Worker
.\.venv\Scripts\python.exe -m uvicorn sallavi_ai_worker.main:app --app-dir apps/ai-worker/src --host 127.0.0.1 --port 8090
```

*(If running standalone API smoke checks without Docker, set `$env:RUN_MIGRATIONS_ON_STARTUP = "false"` before `cargo run -p sallavi-api`.)*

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
    content      = "User prefers Rust Edition 2024 for SALLAVI core services."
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
    content      = "I am learning Rust and want to use it as a major technology in SALLAVI."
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
        content_text = "# SALLAVI Notes`nPostgreSQL is the authoritative memory store."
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

Run live PostgreSQL integration tests (requires running Docker Compose PostgreSQL and `.env`):

```powershell
cargo test -p sallavi-infrastructure --test postgres_ingestion -- --ignored
```

---

## Stopping Infrastructure

```powershell
docker compose down
```
