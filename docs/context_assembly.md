# PALLAVI Context Assembly & Token Budget Management (Milestone 04.2)

`POST /api/v1/memories/context` (`AssembleContextUseCase` in `crates/application/src/context.rs`) transforms retrieved semantic candidates into a structured, provenance-preserving, token-budget-bounded context payload ready for future agent/LLM reasoning layers.

No LLM completion or answer generation occurs in Milestone 04.

---

## 1. Execution Pipeline

1. **Validate Input**:
   - Rejects blank queries or queries exceeding `16,384` characters.
   - Clamps `max_memories` to `[1, 50]` (default `PALLAVI_CONTEXT_DEFAULT_MAX_MEMORIES=10`).
   - Validates `token_budget` in `[64, 128000]` (default `PALLAVI_CONTEXT_DEFAULT_TOKEN_BUDGET=2500`).
2. **Reserve System & Query Budgets**:
   - Computes effective query reservation as `max(PALLAVI_CONTEXT_RESERVED_QUERY_TOKENS, count_tokens(query))`.
   - Subtracts `reserved_system_tokens + reserved_query_tokens` from `configured_token_budget` to compute `available_memory_budget`.
3. **Hybrid Retrieval + Optional Reranking**:
   - Invokes `SearchMemoriesUseCase` with a bounded shortlist: when reranking is active, `(max_memories * 2).min(PALLAVI_RERANKER_CANDIDATE_LIMIT).max(max_memories)` (never exceeding `PALLAVI_RERANKER_CANDIDATE_LIMIT` into Python while preserving requested `max_memories`); when reranking is off, `clamp(max_memories * 2, 20, 50)`. Honoring optional `memory_type`, `source`, `tags`, and `enable_reranking`.
   - Falls back cleanly to M03 RRF ranking if reranking is disabled or unavailable.
4. **Relevance-Gated Priority Scoring**:
   - Computes an interpretable score for each hydrated canonical `MemoryRecord` without mutating PostgreSQL rows.
5. **Non-Destructive Overlap Detection & Budget Selection**:
   - Deduplicates any repeated memory IDs (`reason: "duplicate_memory_id"`).
   - Evaluates formatted context blocks sequentially using `TokenCounter`; skips items that exceed `available_memory_budget` (`reason: "token_budget_exceeded"`) or `max_memories` (`reason: "max_memories_reached"`).
   - Computes normalized lexical Jaccard similarity against already-selected memories (`>= 0.85`) and records advisory `overlap_suggestions` without deleting or rewriting memories.
6. **Structured Delimited Assembly**:
   - Formats each selected memory with explicit provenance metadata headers and `---` boundaries so memories are never merged in a way that alters factual meaning:

```text
--- MEMORY [1] ---
id: <uuid>
type: fact
source: manual | created_at: 2026-12-11T13:53:17.953109+00:00 | importance: 0.95 | confidence: 1.00 | priority: 0.9618
content:
<canonical memory content>
--- END MEMORY [1] ---
```

---

## 2. Transparent Memory Prioritization Formula

```text
priority_score = weight_relevance * relevance
               + relevance * (weight_importance * importance
                            + weight_recency    * recency
                            + weight_confidence * confidence)
```

Default weights (configurable via environment variables):
- `PALLAVI_CONTEXT_WEIGHT_RELEVANCE = 0.65` *(must be `> 0.0`)*
- `PALLAVI_CONTEXT_WEIGHT_IMPORTANCE = 0.15`
- `PALLAVI_CONTEXT_WEIGHT_RECENCY = 0.10`
- `PALLAVI_CONTEXT_WEIGHT_CONFIDENCE = 0.10`
- `PALLAVI_CONTEXT_RECENCY_HALF_LIFE_DAYS = 30.0`

Where:
- **`relevance`**: Cross-encoder `rerank_score` (clamped to `[0, 1]`) when reranked; otherwise normalized RRF score `clamp(rrf_score / (2 / (rrf_k + 1)), 0, 1)`.
- **`recency`**: Exponential half-life decay $0.5^{\text{age\_days} / \text{half\_life\_days}} \in (0, 1]$.
- **`importance` & `confidence`**: Authoritative `[0, 1]` scores stored on `MemoryRecord`.

**Relevance Gating Guarantee**: Multiplying `(importance + recency + confidence)` by `relevance` guarantees that a brand-new, high-importance **unrelated** memory (`relevance ≈ 0`) receives near-zero priority and **cannot** outrank an older **relevant** memory.

---

## 3. Token Budget Management (`TokenCounter`)

PALLAVI separates embedding tokenization (`BAAI/bge-m3` / `bge-reranker-v2-m3`) from generation LLM context budgeting:

- **`TokenCountMethod::Estimated` *(Default when `PALLAVI_CONTEXT_TARGET_TOKENIZER` is unset)***:
  - Uses `ConservativeEstimatedTokenCounter` (`tokenizer_name: "conservative_char_word_estimate_v1"`), computing `max(ceil(chars / 3), words + ceil(words / 2), 1)`.
  - Slightly over-estimates token consumption so assembled context safely fits future target models without calling any external tokenizer API.
- **`TokenCountMethod::Exact` *(Only when explicitly configured)***:
  - Configured via `PALLAVI_CONTEXT_TARGET_TOKENIZER=whitespace_v1` (extensible to explicit model tokenizers once an LLM provider is added).
  - Never claims an estimated count is exact.

---

## 4. API Example (`POST /api/v1/memories/context`)

```powershell
$contextBody = @{
    query            = "Which technologies power my personal AI project?"
    max_memories     = 10
    token_budget     = 2500
    enable_reranking = $true
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8080/api/v1/memories/context" `
    -ContentType "application/json" `
    -Body $contextBody | ConvertTo-Json -Depth 6
```

Response fields include:
- `assembled_context`
- `selected_memories` *(with `rrf_rank`, `rrf_score`, `rerank_score`, `relevance_score`, `importance_score`, `recency_score`, `confidence_score`, `priority_score`, `tokens_used`, and canonical `memory` object)*
- `selected_memory_ids`
- `excluded_candidates` *(with `memory_id`, `priority_score`, `relevance_score`, `tokens_needed`, `reason`)*
- `overlap_suggestions` *(non-destructive advisory pairs with `similarity` and `reason`)*
- `token_count`, `token_count_method` (`"estimated"` or `"exact"`), `tokenizer_name`
- `configured_token_budget`, `reserved_system_tokens`, `reserved_query_tokens`, `available_memory_budget`, `remaining_token_budget`
- `retrieval_method`, `ranking_source`, `fallback_reason`, `rerank_model`, `rerank_model_revision`, `scoring_formula`, `latency_ms`
