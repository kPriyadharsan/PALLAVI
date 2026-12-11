# PALLAVI Memory Lifecycle & Temporal Versioning (Milestone 05.1)

PALLAVI tracks changing personal facts and preferences without silently overwriting history or confusing past truths with currently active context.

---

## 1. Two-Timeline Temporal Model

Every `MemoryRecord` preserves both timelines independently:

- **Transaction Time (`recorded_at`, `superseded_at`, `archived_at`)**:
  - `recorded_at`: When PALLAVI persisted this version into PostgreSQL.
  - `superseded_at`: When a newer version replaced an active memory.
  - `archived_at`: When a memory was explicitly archived.
- **Valid Time (`valid_from`, `valid_until`)**:
  - Explicit time window during which the fact or preference held true (e.g., `valid_from` can precede `recorded_at`).
  - When a source does not specify dates, `valid_from` and `valid_until` stay `null` (`None`) — PALLAVI never fabricates exact dates from vague statements.
  - Constraint invariant: whenever both bounds are set, `valid_until >= valid_from`.

---

## 2. Lifecycle States & Explicit Forgetting

| Lifecycle Operation | PostgreSQL `memories` State | PostgreSQL History | Qdrant Active Index | Outbox Event |
| --- | --- | --- | --- | --- |
| **Create (`POST /api/v1/memories`)** | `lifecycle_status = 'active'`, `version = 1` | Preserved (`lineage_id = id`) | Indexed asynchronously | `memory.created` |
| **Supersede (`POST /api/v1/memories/{id}/versions`)** | Old row -> `'superseded'` (`superseded_at`, `superseded_by_memory_id`); New row -> `'active'` (`version = old + 1`, `supersedes_memory_id = old.id`) | Both preserved under shared `lineage_id` | Old point removed; new active version indexed | `memory.superseded` + `memory.created` |
| **Archive (`POST /api/v1/memories/{id}/archive`)** | `'archived'` (`archived_at`) | Content & lineage preserved | Point removed | `memory.archived` |
| **Forget (`DELETE /api/v1/memories/{id}`)** | Row & user content removed (`ON DELETE SET NULL` on surviving version FKs) | Deleted content is **not** retained | Point removed | `memory.deleted` (`memory_id` + `source_id` only) |

---

## 3. PostgreSQL Atomicity & Concurrency Safety

Forward-only SQLx migration [`20261211000005_memory_lifecycle_temporal.sql`](../infrastructure/postgres/migrations/20261211000005_memory_lifecycle_temporal.sql) enforces:
- `SELECT ... FOR UPDATE` row locking in `PgTransactionalMemoryStore::create_memory_version` so two concurrent updates against the same version serialize cleanly: the first commits (`201 Created`) and the second receives `409 Conflict`.
- `idx_memories_unique_supersedes` unique partial index guaranteeing no version can ever be superseded twice.
- `idx_memories_lineage_version` unique index on `(lineage_id, version)` preventing concurrent version-number splits.
- Single-transaction atomicity covering `memory_sources`, `memories` update/insert, BOTH `outbox_events`, and `ingestion_requests` idempotency completion (`Idempotency-Key` supported).

---

## 4. Outbox & Qdrant Synchronization

- `ProcessOutboxBatchUseCase`:
  - `memory.superseded`, `memory.archived`, and `memory.deleted` remove the vector point from Qdrant by `memory_id`.
  - `memory.created` verifies `memory.is_active()` in PostgreSQL before indexing; delayed `memory.created` events for already-superseded, archived, or deleted versions never resurrect stale points in Qdrant.
- `ReindexMemoriesUseCase`:
  - Iterates active (`lifecycle_status = 'active'`) PostgreSQL records only, never re-indexing historical versions.

---

## 5. Active-Only Default Retrieval vs. Opt-In History

- **Default Semantic Search (`POST /api/v1/memories/search`) & Context Assembly (`POST /api/v1/memories/context`)**:
  - `include_historical` defaults to `false`.
  - Even if a superseded/archived Qdrant vector has not yet been pruned by the outbox worker, Rust filters hydrated PostgreSQL records by `memory.is_active()`, excluding outdated conflicting memories.
- **Opt-In Historical & Point-in-Time Retrieval (`include_historical: true`, optional `as_of`)**:
  - Queries historical PostgreSQL records (`superseded` / `archived` / valid-time window) alongside Qdrant active results and flags them explicitly with `"historical": true` and lifecycle/version headers (`lifecycle: superseded (v1)`).
- **Version History Endpoint (`GET /api/v1/memories/{id}/history`)**:
  - Accepts any memory UUID in a lineage chain and returns `lineage_id`, `current_active_memory`, and all surviving `versions` ordered oldest-to-newest (`version ASC, recorded_at ASC`) with provenance, validity windows, and `supersession_reason`.

---

## 6. PowerShell API Examples

```powershell
# 1. Create initial memory with optional explicit valid_from
$v1Body = @{
    memory_type = "preference"
    content     = "I prefer Python for backend development."
    source_type = "manual"
    valid_from  = "2026-01-15T00:00:00Z"
} | ConvertTo-Json

$v1 = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8080/api/v1/memories" -ContentType "application/json" -Body $v1Body

# 2. Supersede transactionally with a newer version
$v2Body = @{
    content             = "I now prefer Rust for backend development."
    source_type         = "manual"
    valid_from          = "2026-06-01T00:00:00Z"
    old_valid_until     = "2026-06-01T00:00:00Z"
    supersession_reason = "Adopted Rust Edition 2024"
} | ConvertTo-Json

$v2 = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8080/api/v1/memories/$($v1.memory.id)/versions" -ContentType "application/json" -Body $v2Body

# 3. Inspect complete version history
Invoke-RestMethod "http://127.0.0.1:8080/api/v1/memories/$($v1.memory.id)/history" | ConvertTo-Json -Depth 6

# 4. Opt-in historical search vs active-only default search
$histSearch = @{ query = "Python backend"; include_historical = $true } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8080/api/v1/memories/search" -ContentType "application/json" -Body $histSearch
```
