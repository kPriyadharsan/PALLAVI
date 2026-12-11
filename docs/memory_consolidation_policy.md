# PALLAVI — Memory Consolidation Policy (Milestone 05.3)

PALLAVI enforces **controlled, human/policy-authorized consolidation** rather than silent background merging or automatic deletions.

---

## 1. Duplicate Relationships vs. Temporal Supersession

These two concepts solve different problems and must never be conflated:

| Concept | Storage | Meaning | Effect on Existing Memory |
| --- | --- | --- | --- |
| **Temporal Supersession (M05.1)** | `memories` (`lineage_id`, `version`, `supersedes_memory_id`) | Fact changed over time (e.g., preferred language Python -> Rust). | Previous version moves to `superseded` and is removed from active Qdrant search while preserved in PostgreSQL history. |
| **Duplicate Relationship (M05.3)** | `memory_relationships` (`canonical_memory_id`, `duplicate_memory_id`) | Independently ingested memories express the same enduring claim. | **Both memories stay `active`** until a separate, explicit archival action is invoked. |

PostgreSQL enforces non-self links (`canonical_memory_id <> duplicate_memory_id`), symmetric pair uniqueness (`LEAST`/`GREATEST`), and transaction-level validation preventing duplicate cycles (`A -> B -> C -> A`) and contradictory canonical assignments.

---

## 2. Canonical Memory Selection & Explicit Archival Rules

When confirming a duplicate (`confirmed_duplicate` or `POST /api/v1/memories/duplicates`):

- **Canonical memory must remain active**: Only active memories may form canonical/duplicate relationships.
- **Separate explicit archive boundary**: Confirming a duplicate sets `"archived_automatically": false` and keeps both active.
- **Survivor verification before archiving**: Explicit archival (`POST /api/v1/memories/duplicates/{relationship_id}/archive` or `archive_redundant_memory`) verifies:
  1. A confirmed duplicate `MemoryRelationship` exists;
  2. The surviving `canonical_memory_id` exists and is still `active` (and distinct from the candidate);
  3. The candidate memory is not currently acting as the canonical memory of other active duplicates and is not already `superseded`.
- **Single-action isolation**:
  - `confirmed_duplicate` links without archiving;
  - `dismissed` suppresses unchanged suggestions without mutating data;
  - `preserve_both` confirms coexistence;
  - `create_new_version` performs M05.1 supersession without inventing missing valid-time dates;
  - `archive_redundant_memory` removes only the explicitly selected duplicate from active Qdrant retrieval via transactional `memory.archived` outbox while preserving PostgreSQL history;
  - `DELETE /api/v1/memories/{id}` remains explicit forgetting (`ON DELETE SET NULL` keeps review audit logs while removing user content).

---

## 3. Actor Representation & Future Authorization Boundaries

PALLAVI's local HTTP API does not yet implement client authentication or per-actor RBAC:

- Unauthenticated API requests are bound to loopback in local development and mapped conservatively to `ReviewActor { actor_kind: "local_dev_reviewer", authenticated: false }` (`actor_trust_note` included in API responses).
- Arbitrary request-body actor labels are treated strictly as advisory audit labels (`reviewer_label`), never as verified privileges.
- **Future Agent Constraint**: Before enabling remote multi-user deployment or autonomous agent execution, policy middleware must require authenticated identities and scope `archive_redundant_memory`, `create_new_version`, and `DELETE` behind explicit user confirmation / capability policies so agents cannot unilaterally erase user memories.
