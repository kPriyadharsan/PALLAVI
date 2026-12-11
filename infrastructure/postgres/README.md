# PostgreSQL Authoritative Store

Schema migrations live in [`migrations/`](./migrations) and are embedded and executed via SQLx (`sqlx::migrate!`).

## Initial Tables

- `memory_sources`: Provenance metadata (`id`, `source_kind`, `uri`, `title`, `external_ref`, `metadata`, `created_at`, `updated_at`).
- `memories`: Authoritative structured memory records (`id`, `memory_type`, `content`, `source`, `source_id`, `importance`, `confidence`, `metadata`, `created_at`, `updated_at`) with check constraints, foreign key reference to `memory_sources`, GIN index on `metadata`, and automatic `updated_at` trigger.
