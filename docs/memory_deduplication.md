# PALLAVI — Memory Deduplication Design (Milestone 05.2)

PALLAVI separates **detection** from **consolidation**. Milestone 05.2 performs read-only, evidence-backed analysis without automatically merging, superseding, archiving, or deleting any stored `MemoryRecord`.

---

## 1. Exact Duplicates vs. Semantic Duplicates

| Category | Definition in PALLAVI | Confidence | Typical Evidence |
| --- | --- | --- | --- |
| **Exact Duplicate (`exact_duplicate`)** | Raw text or trimmed case/whitespace/punctuation-normalized text is identical within an active, non-disjoint lifecycle state (`normalize_dedup_key` / `normalize_for_comparison`). | `high` | `exact_normalized_text`, `lifecycle_state` |
| **Semantic Duplicate (`semantic_duplicate`)** | Distinct phrasing expresses the same deterministic `(subject, scoped_attribute, value)` claim, or carries high meaningful-token Jaccard overlap (`>= 0.72`) without differing entities, numeric tokens, dates, or negation polarity. | `medium` / `low` | `matched_subject_attribute`, `lexical_token_overlap`, `semantic_retrieval_score` |
| **Potential Duplicate (`potential_duplicate`)** | Matches a historical/archived memory by normalized text, or shares substantial lexical (`>= 0.50`) + shared entity/vector signal that requires human review before action. | `medium` / `low` | `lexical_token_overlap`, `shared_entities`, `lifecycle_state` |

Two memories with identical normalized words across **explicitly disjoint** valid-time bounds (`valid_until <= other.valid_from`) are **never** classified as duplicates to merge; they classify as `historical_change` so distinct valid periods stay preserved.

---

## 2. Candidate Generation Without Full-Table Scans

`AnalyzeMemoryUseCase` (`POST /api/v1/memories/analyze`) never scans PostgreSQL row-by-row:

1. **Authoritative Target Load**: Loads `memory_id` from PostgreSQL (`404 Not Found` if missing).
2. **M03 Hybrid Retrieval**: Generates one `BAAI/bge-m3` query vector for the target memory content, queries Qdrant `dense` and `sparse` indexes, and fuses rankings with Reciprocal Rank Fusion (`RRF`).
3. **Authoritative Hydration**: Fetches candidate `MemoryRecord` rows from PostgreSQL, automatically excluding deleted records and respecting `candidate_limit` (default `10`, hard cap `30`).
4. **Optional Lineage & Historical Candidates**: When `include_historical: true`, merges indexed PostgreSQL version-lineage records (`find_history_by_memory_id`) and bounded non-active historical candidates alongside active hits.
5. **Optional Single-Residency Reranking**: Only invokes `BAAI/bge-reranker-v2-m3` when `enable_reranking: true` is requested, preserving `PALLAVI_MODEL_RESIDENCY_POLICY=single` and falling back cleanly to `hybrid_rrf_fallback` on reranker unavailability.

---

## 3. Non-Destructive Human Review & Future Consolidation

Every item returned by `POST /api/v1/memories/analyze` carries `recommended_action`:

- `confirm_duplicate`: High-confidence duplicate candidate surfaced for future explicit consolidation or archiving.
- `preserve_both`: Compatible historical, contextual, or multi-period memories that should remain separate.
- `review`: Potential/semantic duplicate or uncertain match needing user or agent confirmation.
- `dismiss` / `no_action`: No follow-up required.

Automatic merging and batch consolidation remain deferred to a future milestone so no authoritative user memory or provenance is ever silently dropped.
