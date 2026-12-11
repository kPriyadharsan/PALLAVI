# PALLAVI — Memory Review Workflow (Milestone 05.3)

PALLAVI separates **detection** (M05.2), **review & confirmation** (M05.3), **temporal versioning** (M05.1), and **explicit archival**. No analysis call or review suggestion can silently overwrite, archive, or delete an authoritative memory.

---

## 1. Detection vs. Confirmation vs. Action

| Stage | Endpoint / Entry Point | Mutation Behavior |
| --- | --- | --- |
| **Read-Only Analysis** | `POST /api/v1/memories/analyze` (`persist_reviews: false`) | Evaluates candidates via BGE-M3 + RRF; zero database writes. |
| **Persist Suggestion** | `POST /api/v1/memories/reviews` (or `analyze` with `persist_reviews: true`) | Persists `pending` `MemoryReview` rows + `created` audit events, deduplicating by canonical pair + live memory fingerprints. |
| **Review Decision** | `POST /api/v1/memories/reviews/{review_id}/resolve` | Applies one explicit decision inside an atomic PostgreSQL transaction + append-only `memory_review_decisions` log. |
| **Confirm Duplicate Link** | `confirmed_duplicate` or `POST /api/v1/memories/duplicates` | Records durable `MemoryRelationship` (`duplicate`) while **preserving both memories active**. |
| **Explicit Archival (Workflow E)** | `POST /api/v1/memories/duplicates/{relationship_id}/archive` or `archive_redundant_memory` | Requires prior confirmed duplicate relationship + verified active canonical memory; transitions only the duplicate to `archived` and emits `memory.archived` outbox event. |
| **Confirm Temporal Change (Workflow D)** | `create_new_version` via `/reviews/{review_id}/resolve` | Supersedes old memory atomically via M05.1 logic, emits `memory.superseded` + `memory.created`, keeps unknown valid dates `NULL`. |

---

## 2. Review Lifecycle States

A `MemoryReview` moves through explicit states:

1. **`pending`**: Initial persisted suggestion waiting for explicit review. Unchanged identical pairs reuse the active pending row (`idx_memory_reviews_unique_pending_pair`).
2. **`confirmed`**: Reviewed as valid/compatible (`preserve_both`), confirmed conflict (`potential_conflict_confirmed`), or confirmed historical evolution (`historical_change_confirmed`) without immediately archiving or creating a new version.
3. **`dismissed`**: Marked non-issue (`dismissed`) with a **mandatory reason**. Identical unchanged fingerprints are suppressed from endlessly regenerating identical pending reviews (`suppressed_by_dismissal`).
4. **`resolved`**: Terminal action recorded (`confirmed_duplicate`, `archive_redundant_memory`, or `create_new_version`). Once `confirmed_duplicate`, a separate `archive_redundant_memory` (or `/duplicates/{relationship_id}/archive`) may still be invoked explicitly.
5. **`stale`**: Automatically invalidated whenever either referenced memory changes content, version, lifecycle status, or valid-time bounds (`compute_memory_fingerprint` mismatch) or is deleted. Prior audit history stays intact; fresh analysis or bounded rescan opens new `pending` suggestions for the updated state.

---

## 3. Stale Invalidation & Bounded Rescanning

- **Transactional lifecycle hooks**: `create_memory_version`, `archive_memory_with_event`, and `delete_memory_with_event` atomically transition affected `pending` reviews to `stale` and append a `stale` event to `memory_review_decisions`.
- **Resolution-time fingerprint guard**: `resolve_review` locks both memories `FOR UPDATE` in deterministic UUID order (`low_id`, `high_id`), recomputes live SHA-256 fingerprints, and commits `stale` + returns `409 Conflict` if either memory changed or disappeared after analysis.
- **Bounded optional rescan**: `POST /api/v1/memories/reviews/rescan` inspects up to `max_reviews` (max `20`) stale/pending review targets using `BAAI/bge-m3` (`enable_reranking: false`), preserving `PALLAVI_MODEL_RESIDENCY_POLICY=single` and avoiding full-table PostgreSQL scans.

---

## 4. Concurrency, Idempotency & Audit Trail

- Row-level `FOR UPDATE` locking + optimistic `expected_version` prevent concurrent duplicate or conflicting resolutions from racing on the same `MemoryReview` (exactly one succeeds; concurrent callers receive `409 Conflict`).
- `Idempotency-Key` support on `POST /api/v1/memories/reviews/{review_id}/resolve`, `POST /api/v1/memories/duplicates`, and `POST /api/v1/memories/duplicates/{relationship_id}/archive` commits idempotency responses inside the same PostgreSQL transaction (`complete_idempotency_tx`) so retries replay exact JSON cleanly without double writes.
- Every creation, confirmation, dismissal, staleness invalidation, version creation, and archival writes an immutable row to `memory_review_decisions`.
