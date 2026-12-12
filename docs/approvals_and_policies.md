# PALLAVI Authorization Policies & Human Approvals (Milestone 06)

## 1. Fine-Grained Capabilities (`Capability`)

Authorization is **default-deny**: callers must hold the exact required capability (`principal_capabilities ∩ credential.assigned_scopes`) AND satisfy principal-type boundaries in `PolicyEngine`:

| Domain | Capabilities |
| :--- | :--- |
| Memory Lifecycle | `memory:read`, `memory:search`, `memory:create`, `memory:version`, `memory:archive`, `memory:delete` |
| Review & Consolidation | `review:read`, `review:create`, `review:decide` |
| Context & Indexing | `context:assemble`, `indexing:read`, `indexing:reindex` |
| Agent Execution | `agent:execute`, `agent:delegate` |
| Security Governance | `security:manage`, `credentials:manage`, `approvals:manage` |

---

## 2. Role Templates

- **`owner`**: Full administrative + memory capabilities (human bootstrap owner only).
- **`human_user`**: Memory read/search/create/version/archive/delete, review read/create/decide, context assembly, indexing read. Lacks `security:manage`, `credentials:manage`, `approvals:manage`, `indexing:reindex`.
- **`agent`**: `memory:read`, `memory:search`, `memory:create`, `memory:version`, `review:read`, `review:create`, `context:assemble`, `agent:execute`. Lacks delete, archive, review decide, reindex, and all governance scopes.
- **`internal_service`**: `memory:read`, `indexing:read`, `indexing:reindex`. Blocked from human review decisions and memory deletion/archival.

---

## 3. Protected Actions & Transactional Approval Binding

Even when a caller holds the required capability, `PolicyEngine` returns `PolicyDecision::RequireApproval` (`HTTP 428 Precondition Required`, error code `approval_required`) for high-impact or agent-initiated state-changing actions:

1. `DELETE /api/v1/memories/{id}` (`memory.delete`) — all callers.
2. `POST /api/v1/memories/{id}/archive` (`memory.archive`) — all callers.
3. `POST /api/v1/memories/duplicates/{relationship_id}/archive` (`duplicate.archive`) — all callers.
4. `POST /api/v1/memories/{id}/versions` (`memory.version`) — whenever initiated by an `agent` principal.
5. `POST /api/v1/memories/reviews/{review_id}/resolve` (`review.resolve.*`) — `archive_redundant_memory` for all callers; `create_new_version`, `confirmed_duplicate`, `potential_conflict_confirmed`, `historical_change_confirmed` for `agent` callers.
6. `PUT /api/v1/security/principals/{id}/capabilities` (`principals.permissions.manage`) — all callers.
7. Privileged credential creation/rotation/revocation (`credentials.manage`) — whenever the target principal or scopes include privileged capabilities (`security:manage`, `credentials:manage`, `approvals:manage`, `memory:delete`, `indexing:reindex`) or `owner`.

### Single-Use Anti-TOCTOU Execution Flow

1. Caller creates a pending request via `POST /api/v1/security/approvals`, binding:
   - `requesting_principal_id`
   - `action`, `resource_kind`, ordered `resource_ids`
   - canonical SHA-256 `payload_sha256`
   - live PostgreSQL `expected_fingerprints` (captured at request creation time)
   - expiration (`PALLAVI_APPROVAL_TTL`, default `900s`)
2. An active **human** with `approvals:manage` approves via `POST /api/v1/security/approvals/{id}/approve`. Agents receive `403 Forbidden` if they attempt approval.
3. Caller executes the protected operation supplying `X-Approval-Id: <uuid>`.
4. Inside **one PostgreSQL transaction**, `PgSecurityStore` locks the approval row (`FOR UPDATE`) and target memory/review rows (`FOR UPDATE`), verifies ownership, human decider, expiry, payload hash, and live `compute_memory_fingerprint` match, executes the mutation + outbox insertion, marks the approval `consumed`, and appends to `security_audit_events`. Any failure or concurrent replay rolls back or returns `409 Conflict`.
