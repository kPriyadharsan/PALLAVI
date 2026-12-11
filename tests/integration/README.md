# Integration Tests

- **Axum HTTP API Router & Ingestion Tests**: [`apps/api/tests/health_routes.rs`](../../apps/api/tests/health_routes.rs) and [`apps/api/tests/memory_routes.rs`](../../apps/api/tests/memory_routes.rs) exercise all REST endpoints, OpenAPI schema generation, restrictive CORS, validation, error mapping, and deterministic ingestion/outbox behavior.
- **Live PostgreSQL Transactional & Outbox Integration Tests**: [`crates/infrastructure/tests/postgres_ingestion.rs`](../../crates/infrastructure/tests/postgres_ingestion.rs) tests SQLx migrations, atomic source + memory + outbox batch persistence, outbox locking/retries, rollback on constraint conflict, and atomic deletion with `memory.deleted` events. Marked `#[ignore]` so offline test runs remain honest; execute against running Docker Compose PostgreSQL with:

```powershell
cargo test -p pallavi-infrastructure --test postgres_ingestion -- --ignored
```
