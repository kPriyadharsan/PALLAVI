# PALLAVI Semantic Memory & Vector Retrieval — Learning Guide

This guide explains how **PALLAVI**'s Milestone 03 semantic memory system works under the hood, why each technology is used, and how to operate or troubleshoot it locally.

---

## 1. Why Embeddings Are Needed

Traditional SQL `LIKE` or exact keyword queries only find memories when you type the *exact* words you originally stored.  
If you saved *"I prefer Rust for systems infrastructure"* and later ask *"What programming language do I like for backend core?"*, keyword matching fails.

**Embeddings** convert text into numeric representations that capture **meaning** (semantics) and **important terms** (lexical weights), allowing PALLAVI to retrieve relevant memories even when phrased differently.

---

## 2. Dense vs. Sparse Embeddings

PALLAVI uses **hybrid representations** rather than relying on only one type of vector:

| Representation | What it captures | Strengths | Weaknesses |
| --- | --- | --- | --- |
| **Dense vector** (1024 floats) | Overall semantic meaning and context | Finds paraphrases and synonyms (*"car"* ↔ *"automobile"*) | Can miss exact rare identifiers, error codes, or project names |
| **Sparse vector** (token IDs + weights) | Learned lexical term importance (similar to neural BM25/SPLADE) | Excels at exact names (`PALLAVI`, `SQLx`, `Qdrant`, UUIDs) | Less effective when zero words overlap |

Combining both gives you semantic recall **and** exact-term precision.

---

## 3. Why `BAAI/bge-m3` Is Selected

`BAAI/bge-m3` (from Beijing Academy of Artificial Intelligence) is an open-source, multilingual embedding model that produces **both** a 1024-dimension dense vector **and** sparse lexical weights in a **single forward pass**.

- Runs locally on CPU (or CUDA GPU when available) — no paid external API key required.
- Leaves room for future **BGE Reranker v2 M3** cross-encoder reranking in a later milestone.
- Loaded **lazily** in Python so the AI worker starts quickly and does not download multi-gigabyte weights during unit tests.

---

## 4. How Python Communicates with Rust

PALLAVI keeps responsibilities strictly separated:

- **Rust (`pallavi-api` / `pallavi-infrastructure`)** owns HTTP APIs, PostgreSQL, Qdrant, outbox leases, retries, hybrid ranking, and security policies.
- **Python (`pallavi_ai_worker`)** owns ML inference (`BAAI/bge-m3` loading and vector generation). Python **never** writes to PostgreSQL or Qdrant directly.

Communication happens over loopback HTTP (`127.0.0.1:8090`) authenticated by the shared `AI_WORKER_INTERNAL_TOKEN` (`x-internal-service-token` header, checked with constant-time `hmac.compare_digest`):

1. `POST /api/v1/embeddings`: Rust sends a batch of texts; Python returns validated `dense` (`1024` finite floats) and `sparse` (`indices`, `values`) vectors.
2. `GET /api/v1/embeddings/health`: Rust checks whether `FlagEmbedding` is installed, weights are cached locally, and the model is ready.

---

## 5. How Qdrant Stores Vectors

Qdrant is PALLAVI's **derived vector search index** (never the source of truth):

- **Versioned collection**: `pallavi_memories_v1` (configurable via `QDRANT_COLLECTION_NAME`).
- **Named vectors**: `dense` (1024 dimensions, Cosine distance) and `sparse` (lexical indices + float weights).
- **Deterministic point IDs**: Each Qdrant point uses the PostgreSQL `memory_id` UUID string directly, so re-indexing the same memory overwrites cleanly without duplicates.
- **Minimal metadata payload**: Only `memory_id`, `memory_type`, `source`, `source_id`, `tags`, `created_at`, and `updated_at` are stored for filtering — raw `content` lives authoritatively in PostgreSQL.

---

## 6. How Outbox-Driven Indexing Works

PALLAVI **never** calls Qdrant inside the `POST /api/v1/memories` HTTP handler. Instead:

1. Creating or deleting a memory writes the `memories` change **and** an `outbox_events` row (`memory.created` or `memory.deleted`) in **one atomic PostgreSQL transaction**.
2. A background Tokio worker (`ProcessOutboxBatchUseCase`) polls `outbox_events` using `FOR UPDATE SKIP LOCKED` and a fenced worker lease (`locked_by`, `locked_until`).
3. For `memory.created`: Rust fetches the latest `MemoryRecord` from PostgreSQL (skipping if it was already deleted), calls Python `/api/v1/embeddings`, upserts into Qdrant, and marks the outbox event `processed` only while the lease is still valid.
4. For `memory.deleted`: Rust deletes the point from Qdrant by UUID and then marks the outbox event `processed`.
5. On transient failures (e.g., Python worker restarting), events retry with exponential backoff up to `max_attempts`, then move to `dead_letter` for inspection or requeue.

---

## 7. How Hybrid Search Works

When you call `POST /api/v1/memories/search`:

1. Rust validates the query and optional filters (`memory_type`, `source`, `tags`).
2. Rust calls Python `/api/v1/embeddings` to get the query's `dense` and `sparse` vectors.
3. Rust queries Qdrant's `dense` vector index and `sparse` vector index separately with the translated metadata filter.
4. Rust fuses both ranked lists with **RRF**, deduplicates by `memory_id`, and fetches the canonical `MemoryRecord`s from PostgreSQL (`find_by_ids`).
5. Any stale Qdrant hit whose PostgreSQL row was deleted is automatically filtered out.

---

## 8. What Reciprocal Rank Fusion (RRF) Does

Dense cosine similarity scores and sparse dot-product scores live on completely different numerical scales — adding them directly is mathematically arbitrary.

**Reciprocal Rank Fusion (RRF)** combines results using **rank position** instead of raw scores:

$$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_r(d)}$$

With $k = 60$, a memory ranked #1 in dense and #3 in sparse scores $\frac{1}{61} + \frac{1}{63}$, beating a memory that only appeared at #1 in one list ($\frac{1}{61}$). RRF is simple, parameter-stable, and requires no score calibration.

---

## 9. Installing the Model Locally & Configuring CPU / GPU

PALLAVI defaults to a **CPU-first** setup:

```powershell
# Install optional ML dependencies (FlagEmbedding + PyTorch) into .venv
.\.venv\Scripts\python.exe -m pip install -e "./apps/ai-worker[embeddings]"

# Explicitly download BAAI/bge-m3 weights (~2.2 GB)
.\.venv\Scripts\python.exe -c "from FlagEmbedding import BGEM3FlagModel; BGEM3FlagModel('BAAI/bge-m3', use_fp16=False)"
```

Relevant `.env` settings:

- `PALLAVI_EMBEDDING_PROVIDER=bge_m3` (`none` disables embeddings cleanly)
- `PALLAVI_EMBEDDING_MODEL=BAAI/bge-m3`
- `PALLAVI_EMBEDDING_DEVICE=cpu` (set to `cuda` only when a compatible NVIDIA GPU + CUDA PyTorch build are installed)
- `PALLAVI_EMBEDDING_MODEL_PATH=` (optional path to an offline/local model directory)
- `PALLAVI_EMBEDDING_USE_FP16=false` (recommended `false` on CPU, `true` on CUDA GPUs)

---

## 10. Running Tests Without Model Weights

Ordinary CI and local test runs **do not** download `BAAI/bge-m3`:

- `cargo test --workspace`: Uses in-memory mock `EmbeddingProvider` and `VectorStore` implementations to verify RRF math, validation, outbox logic, and HTTP routes.
- `.\.venv\Scripts\python.exe -m pytest -v`: Uses `MockEmbeddingBackend` to test FastAPI `/api/v1/embeddings` schemas, auth, validation, and health states.
- `cargo test -p pallavi-infrastructure --test qdrant_semantic -- --ignored`: Tests real PostgreSQL + Qdrant hybrid indexing, search, reindex, and deletion using deterministic 1024-dim vectors.
- `cargo test -p pallavi-infrastructure --test real_bge_m3 -- --ignored`: Separated test that exercises the real `BAAI/bge-m3` model via the live Python worker; run only when model weights are installed.

---

## 11. Reindexing & Migrating Between Model / Collection Versions

If you recover from an outage, want to retry dead-lettered events, or upgrade to a new embedding model/collection version:

1. **Recover missing vectors or retry failed events** (safe, non-destructive):
   ```powershell
   Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8080/api/v1/memories/reindex" -ContentType "application/json" -Body '{"mode":"missing_only","reprocess_failed_outbox":true}'
   ```
2. **Migrate to a new model or dimension**:
   - Create a new versioned collection (e.g. `QDRANT_COLLECTION_NAME=pallavi_memories_v2`) rather than overwriting the active collection in place.
   - Start PALLAVI pointing to the new collection and run `{"mode":"full","reprocess_failed_outbox":false}` so every authoritative PostgreSQL memory is embedded with the new model into `v2`.
   - Verify search quality on `v2` before retiring `v1`.

---

## 12. Troubleshooting Unavailable Models and Qdrant

- **`GET /api/v1/indexing/health` shows `embedding.status: not_installed` or `not_downloaded`**:
  - Python worker is reachable, but `FlagEmbedding`/`torch` are not installed or `BAAI/bge-m3` is not cached locally. Install `.[embeddings]` and download the model, or continue using manual memory CRUD (`POST /api/v1/memories`) which requires no ML model.
- **`embedding.status: worker_unreachable` / `worker_auth_failed`**:
  - Start the Python worker (`uvicorn pallavi_ai_worker.main:app --app-dir apps/ai-worker/src --host 127.0.0.1 --port 8090`) and verify `AI_WORKER_INTERNAL_TOKEN` matches in `.env`.
- **`qdrant.state: down` or Qdrant authentication error**:
  - Run `docker compose up -d --wait` and check `docker compose ps`. Ensure `QDRANT_URL=http://127.0.0.1:6334` and that `QDRANT_API_KEY` matches Qdrant's server configuration (blank locally).
- **`outbox` shows `failed` or `dead_letter > 0`**:
  - Once the worker/model/Qdrant issue is resolved, call `POST /api/v1/memories/reindex` with `reprocess_failed_outbox: true` to requeue failed/dead-lettered events cleanly.
