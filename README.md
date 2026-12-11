# SALLAVI

**SALLAVI** is a modular, local-first Personal AI Agent infrastructure engineered with a **Rust (Edition 2024)** core, a **Python 3.12+ FastAPI** AI/ML inference worker, **PostgreSQL** as the authoritative structured memory store, and **Qdrant** as the vector search index.

> **Repository:** <https://github.com/kPriyadharsan/SALLAVI>  
> **Current Phase:** Milestone 01 — Foundation & System Architecture  
> **Architecture Reference:** [docs/architecture.md](docs/architecture.md)

---

## Architecture Overview

| Layer / Service | Location | Responsibility |
| --- | --- | --- |
| **Domain** | [`crates/domain`](crates/domain) | Pure entities (`MemoryRecord`, `MemorySource`), value objects, validation rules, and `DomainError`. Zero DB or HTTP dependencies. |
| **Application** | [`crates/application`](crates/application) | Repository traits, vector store ports, embedding/reranking contracts, readiness probes, and use cases. |
| **Infrastructure** | [`crates/infrastructure`](crates/infrastructure) | Env config (with secret redaction), structured tracing, SQLx PostgreSQL pool/migrations, Qdrant gRPC adapter (`1024`-dim dense + sparse), and AI worker HTTP client. |
| **Rust API** | [`apps/api`](apps/api) | Axum HTTP server, `/api/v1/health/live`, `/api/v1/health/ready`, Tower middleware (request IDs, tracing, timeouts, restrictive CORS), and Utoipa OpenAPI/Swagger UI. |
| **Python AI Worker** | [`apps/ai-worker`](apps/ai-worker) | Independent FastAPI service with Pydantic contracts and lazy-initialized module stubs for `BAAI/bge-m3` embeddings, `BAAI/bge-reranker-v2-m3`, and extraction. |
| **Migrations** | [`infrastructure/postgres/migrations`](infrastructure/postgres/migrations) | Authoritative SQLx schema (`memory_sources`, `memories`, indexes, check constraints, `updated_at` triggers). |

---

## Prerequisites (Windows)

- **Rust** stable toolchain (1.88+ / Edition 2024; pinned via [`rust-toolchain.toml`](rust-toolchain.toml))
- **Visual Studio 2022 Build Tools** (MSVC linker for `x86_64-pc-windows-msvc`)
- **Python 3.12+**
- **Docker Desktop** *(optional for standalone API smoke testing, required for local PostgreSQL + Qdrant containers)*

---

## How to Start SALLAVI (For Now — Milestone 01)

### 1. Clone & Configure Environment

```powershell
git clone https://github.com/kPriyadharsan/SALLAVI.git
cd SALLAVI
Copy-Item .env.example .env
```

Open `.env` and replace `POSTGRES_PASSWORD` (and the matching password inside `DATABASE_URL`) with a local password.

### 2. Set Up Python Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".\apps\ai-worker[dev]"
```

### 3. Option A — Full Local Stack (With Docker Desktop)

Start PostgreSQL and Qdrant:

```powershell
docker compose up -d
docker compose ps
```

Then start both services in separate PowerShell terminals:

```powershell
# Terminal 1 — Rust Core API (runs SQLx migrations automatically on startup)
cargo run -p sallavi-api
```

```powershell
# Terminal 2 — Python AI Worker
.\.venv\Scripts\python.exe -m uvicorn sallavi_ai_worker.main:app --app-dir apps/ai-worker/src --host 127.0.0.1 --port 8090
```

### 3. Option B — Standalone Without Docker (Quick API & Worker Check)

If Docker Desktop is not installed yet, you can still start both HTTP servers to inspect liveness, OpenAPI/Swagger UI, and readiness behavior:

```powershell
# Terminal 1 — Rust Core API without startup DB migrations
$env:RUN_MIGRATIONS_ON_STARTUP = "false"
cargo run -p sallavi-api
```

```powershell
# Terminal 2 — Python AI Worker
.\.venv\Scripts\python.exe -m uvicorn sallavi_ai_worker.main:app --app-dir apps/ai-worker/src --host 127.0.0.1 --port 8090
```

*(Note: `GET /api/v1/health/ready` on the Rust API will return HTTP `503` until PostgreSQL and Qdrant are running.)*

---

## Endpoints

| Service | Endpoint | Purpose |
| --- | --- | --- |
| Rust API | `http://127.0.0.1:8080/api/v1/health/live` | Liveness check (`200 OK`) |
| Rust API | `http://127.0.0.1:8080/api/v1/health/ready` | PostgreSQL + Qdrant readiness (`200` / `503`) |
| Rust API | `http://127.0.0.1:8080/swagger-ui/` | Interactive Swagger UI |
| Rust API | `http://127.0.0.1:8080/api/v1/openapi.json` | OpenAPI 3.1 JSON specification |
| AI Worker | `http://127.0.0.1:8090/api/v1/health/live` | Worker liveness check (`200 OK`) |
| AI Worker | `http://127.0.0.1:8090/api/v1/health/ready` | Lazy model lifecycle status (`200 OK`) |
| AI Worker | `http://127.0.0.1:8090/docs` | FastAPI OpenAPI docs |

Quick PowerShell check:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/api/v1/health/live
Invoke-RestMethod http://127.0.0.1:8090/api/v1/health/live
Invoke-RestMethod http://127.0.0.1:8090/api/v1/health/ready
```

---

## Verification & Tests

Run all formatting, Clippy, Rust tests, and Python tests at once:

```powershell
.\scripts\verify-all.ps1
```

Or run individually:

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
.\.venv\Scripts\python.exe -m pytest
```

---

## Stopping Infrastructure

```powershell
docker compose down
```
