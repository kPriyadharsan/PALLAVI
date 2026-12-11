# Docker Infrastructure Notes

Local development infrastructure is orchestrated via root [`docker-compose.yml`](../../docker-compose.yml).

## Services

- **PostgreSQL (`postgres:17.5-alpine`)**: Authoritative structured memory database with persistent volume `sallavi_postgres_data`.
- **Qdrant (`qdrant/qdrant:v1.16.3`)**: Vector storage and hybrid dense + sparse similarity engine with persistent volume `sallavi_qdrant_data`.

## Design Choices

- All container tags are explicitly pinned (never `latest`).
- Ports bind to `127.0.0.1` by default for local workstation security; override `POSTGRES_HOST_BIND` / `QDRANT_HOST_BIND` only when explicitly required.
- No cloud credentials are required for local development. For managed PostgreSQL and Qdrant Cloud deployments, replace `DATABASE_URL`, `QDRANT_URL`, and `QDRANT_API_KEY` via environment variables without modifying `crates/domain` or `crates/application`.
