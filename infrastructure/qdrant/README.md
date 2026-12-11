# Qdrant Vector Store Configuration

Qdrant serves as PALLAVI's vector index for dense + sparse similarity search. PostgreSQL remains the authoritative source of truth for all memory records.

## Planned BGE-M3 Hybrid Collection Layout

- **Dense vector (`dense`)**: `1024` dimensions, `Cosine` distance (aligned with `BAAI/bge-m3`).
- **Sparse vector (`sparse`)**: Named sparse vector space for learned lexical weights (configurable `QDRANT_SPARSE_USE_IDF`).
- **Payload storage**: `on_disk_payload = true` by default (`QDRANT_ON_DISK_PAYLOAD`).
- See [`collection_spec.example.json`](./collection_spec.example.json) for the default collection contract initialized by `QdrantVectorStore::ensure_collection`.
