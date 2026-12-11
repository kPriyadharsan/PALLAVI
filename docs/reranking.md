# PALLAVI Cross-Encoder Reranking (Milestone 04.1)

Cross-encoder reranking refines the top shortlist returned by Milestone 03 hybrid retrieval (`dense` + `sparse` vectors fused via **Reciprocal Rank Fusion**) without replacing PostgreSQL authority or Qdrant indexing.

---

## 1. Architecture & Request Flow

1. **Hybrid Shortlist (`POST /api/v1/memories/search` or `POST /api/v1/memories/context`)**:
   - Rust (`SearchMemoriesUseCase`) fetches `dense` and `sparse` candidates from Qdrant, fuses them via RRF ($score = \sum \frac{1}{k + rank}$), and hydrates canonical `MemoryRecord` entries from PostgreSQL.
   - When reranking is requested (`enable_reranking: true` or `PALLAVI_RERANKER_ENABLED=true`), Rust requests up to `PALLAVI_RERANKER_CANDIDATE_LIMIT` (default `25`, max `100`) candidates before truncating to the caller's `limit`.
2. **Cross-Encoder Scoring (Python AI Worker)**:
   - Rust calls `POST http://127.0.0.1:8090/api/v1/rerank` over loopback with `x-internal-service-token`.
   - Python (`BgeRerankerService` -> `FlagEmbedding.FlagReranker` for `BAAI/bge-reranker-v2-m3`) scores `[query, candidate.text]` pairs using CPU inference (`batch_size=1`, `use_fp16=False`, `max_length=512`, `normalize=True`).
   - Python validates uniqueness of candidate IDs, batch bounds (`PALLAVI_RERANKER_MAX_CANDIDATES`), and finite float scores (`math.isfinite`).
   - Python **never** reads PostgreSQL or writes Qdrant.
3. **Deterministic Reordering & Honest Fallback**:
   - Rust sorts hydrated candidates by `rerank_score` descending (breaking ties deterministically by `rrf_rank` and `memory_id`) and sets:
     - `ranking_source`: `"cross_encoder_reranked"`
     - `rerank_model`: `"BAAI/bge-reranker-v2-m3"`
     - `rerank_model_revision`: revision string when known
   - If reranking is disabled, unconfigured, unavailable, times out, returns invalid/missing candidate scores, or hits insufficient RAM (`MemoryError`), Rust **never fabricates scores** and returns the canonical PostgreSQL records ordered by M03 RRF with:
     - `ranking_source`: `"hybrid_rrf"` (when disabled) or `"hybrid_rrf_fallback"` (when requested/enabled but failed/unconfigured)
     - `fallback_reason`: diagnostic explanation without exposing secrets.

---

## 2. CPU & Memory Residency Strategy

Running both `BAAI/bge-m3` (~2.2 GB weights) and `BAAI/bge-reranker-v2-m3` (~2.19 GB weights) simultaneously on an ~7.7 GB RAM CPU laptop risks excessive paging or out-of-memory errors.

PALLAVI solves this with `ModelResidencyCoordinator` (`apps/ai-worker/src/pallavi_ai_worker/services/residency.py`) controlled by `PALLAVI_MODEL_RESIDENCY_POLICY`:

| Policy | Behavior | Recommended Hardware |
| --- | --- | --- |
| `single` *(default)* | Serializes model access under a single async lock and unloads any other resident heavy model (`BgeM3EmbeddingService.unload()` / `BgeRerankerService.unload()` + `gc.collect()`) before loading the requested model. | CPU-only systems (e.g., 8 GB RAM laptops) |
| `shared` | Keeps both models loaded concurrently after first lazy load while still serializing CPU inference to avoid thread/memory spikes. | High-RAM systems (16+ GB RAM or dedicated GPU) |

Both models remain **lazily loaded** (`AI_LAZY_LOAD_MODELS=true`) — neither weights file is loaded on application startup or during offline test suites.

---

## 3. Honest Health Reporting

`GET /api/v1/reranker/health` (Python internal) and `GET /api/v1/indexing/health` (Rust unified status) distinguish:

- `disabled`: `PALLAVI_RERANKER_ENABLED=false`
- `unconfigured`: `PALLAVI_RERANKER_PROVIDER` is unset/blank
- `not_installed`: `FlagEmbedding` / `torch` (`apps/ai-worker[embeddings]`) not installed
- `not_downloaded`: local model cache/path missing when `local_files_only=true` or not present locally
- `lazy_unloaded`: configured and cached/available, awaiting first `POST /api/v1/rerank` call (or temporarily evicted under `single` residency policy)
- `loading` / `ready` / `error`

On `GET /api/v1/indexing/health`, `context_assembly_operational` remains `true` whenever hybrid RRF search is operational, and `rrf_fallback_active: true` honestly indicates that cross-encoder reranking is currently falling back to RRF without marking embedding indexing unhealthy.

---

## 4. Environment Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `PALLAVI_MODEL_RESIDENCY_POLICY` | `single` | `single` or `shared` model residency in Python worker |
| `PALLAVI_RERANKER_ENABLED` | `true` | Enables optional reranking attempt on search & context assembly |
| `PALLAVI_RERANKER_PROVIDER` | *(blank)* | Set to `bge_reranker` once weights are downloaded |
| `PALLAVI_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Hugging Face model ID (`AI_RERANKER_MODEL` fallback supported) |
| `PALLAVI_RERANKER_DEVICE` | `cpu` | Execution device (`cpu`, `cuda`, or `auto`) |
| `PALLAVI_RERANKER_MODEL_PATH` | *(blank)* | Optional explicit local snapshot directory |
| `PALLAVI_RERANKER_REVISION` | *(blank)* | Optional Hugging Face commit hash (verified upstream: `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`) |
| `PALLAVI_RERANKER_BATCH_SIZE` | `1` | Conservative CPU pair batch size |
| `PALLAVI_RERANKER_MAX_LENGTH` | `512` | Cross-encoder max sequence length |
| `PALLAVI_RERANKER_MAX_CANDIDATES` | `30` | Maximum candidates accepted per Python `/api/v1/rerank` request |
| `PALLAVI_RERANKER_CANDIDATE_LIMIT` | `25` | Rust shortlist size fetched from RRF before reranking |
| `PALLAVI_RERANKER_NORMALIZE` | `true` | Applies sigmoid normalization to cross-encoder logits |
| `PALLAVI_RERANKER_LOCAL_FILES_ONLY` | `false` | Disables network downloads inside Hugging Face loader |

---

## 5. Optional Explicit Model Download (CPU)

Weights are **not** downloaded automatically during startup or tests (~2.19 GB for `BAAI/bge-reranker-v2-m3`). To opt in when you want live cross-encoder reranking:

```powershell
$env:HF_HOME = "E:/PALLAVI-model-cache/huggingface"
.\.venv\Scripts\python.exe -c "from FlagEmbedding import FlagReranker; FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=False, devices=['cpu'])"
```

Then set in `.env`:

```env
PALLAVI_RERANKER_PROVIDER=bge_reranker
PALLAVI_RERANKER_DEVICE=cpu
PALLAVI_RERANKER_REVISION=953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e
```
