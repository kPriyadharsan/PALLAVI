# PALLAVI — Memory Conflict Detection & Temporal Awareness (Milestone 05.2)

PALLAVI distinguishes **topical similarity** from **factual contradiction**, and separates **unresolved concurrent conflicts** from **legitimate temporal evolution**.

---

## 1. Similarity Is Not Contradiction

`BAAI/bge-m3` measures vector similarity and `BAAI/bge-reranker-v2-m3` scores query-document relevance. Neither model is a Natural Language Inference (NLI) contradiction classifier. Treating raw embedding similarity or reranker scores as contradiction probability causes false alarms on related, compatible statements:

- `"I use Rust for backend development."` vs. `"I use Python for machine learning."`
  -> Classified as **`related_information`** (`same_subject_different_context`, `recommended_action: preserve_both`).
- `"I live in Chennai."` vs. `"Alice lives in London."`
  -> Different subjects (`self` vs `alice`); never treated as a self-conflict.

When vector similarity is high (`dense_score >= 0.78`) without deterministic attribute/entity/lexical evidence, PALLAVI returns **`insufficient_evidence`** with confidence **`uncertain`** and includes a `model_limitation_notice` explicitly stating that no NLI classifier is configured.

---

## 2. Potential Conflicts vs. Temporal Changes

PALLAVI uses M05.1 bitemporal and lineage fields (`lifecycle_status`, `lineage_id`, `valid_from`, `valid_until`, `recorded_at`) alongside conservative text cues:

| Situation | Classification | Temporal Relationship | Recommended Action |
| --- | --- | --- | --- |
| Records share `lineage_id` or `supersedes_memory_id` chain | `historical_change` (`high`) | `lineage_superseded` | `preserve_both` |
| Incompatible values in explicitly disjoint valid-time windows (`valid_until <= other.valid_from`) | `historical_change` (`high`) | `disjoint_periods` | `preserve_both` |
| Active memory vs. `superseded` / `archived` memory (`include_historical: true`) | `historical_change` (`medium`) | `historical_archived` | `preserve_both` |
| Newer preference carries transition marker (`"I now prefer Rust..."`) vs. older `"I prefer Python..."` without explicit dates | `historical_change` (`medium`) | `unknown` *(explicitly noted)* | `create_new_version` |
| Explicit past phrasing (`"used to"`, `"previously"`, `"formerly"`) vs. current claim | `historical_change` (`medium`) | `unknown` | `create_new_version` |
| Concurrent or both-current claims with incompatible values (`"User lives in City A"` vs `"User currently lives in City B"`, or `"role is student"` vs `"role is employee"`) | `potential_conflict` (`medium` / `uncertain`) | `same_period`, `overlapping_periods`, or `unknown` | `review` |

When `valid_from` and `valid_until` are absent, PALLAVI **never fabricates dates**. `temporal_relationship` is reported honestly as `"unknown"` and confidence reflects that uncertainty.

---

## 3. Evidence-Based API Contract (`POST /api/v1/memories/analyze`)

Example request:

```json
{
  "memory_id": "11111111-1111-1111-1111-111111111111",
  "candidate_limit": 10,
  "include_historical": true,
  "enable_reranking": false
}
```

Key response guarantees:
- `"review_only": true` — analysis never mutates PostgreSQL or Qdrant.
- Each candidate item reports `classification`, `confidence`, `temporal_relationship`, `recommended_action`, retrieval signals (`rrf_score`, `dense_score`, `sparse_score`, `rerank_score`), `lexical_similarity`, `shared_entities`, `shared_tags`, and structured `evidence`.
- Sensitive memory content is excluded from diagnostic logs during analysis.

---

## 4. Future Extension Note

Adding an optional local NLI cross-encoder (for true entailment vs. contradiction vs. neutral scoring on ambiguous active pairs) can slot into an opt-in Python worker endpoint in a future milestone, subject to the existing `PALLAVI_MODEL_RESIDENCY_POLICY=single` RAM budget.
