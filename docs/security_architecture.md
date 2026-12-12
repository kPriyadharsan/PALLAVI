# PALLAVI Security Architecture (Milestone 06)

## 1. Identity & Principal Model

PALLAVI enforces strict separation between **Human**, **Agent**, and **Service** identities:

- **`human`** (`PrincipalType::Human`): Human owner or operator. Only human principals can hold `security:manage`, `credentials:manage`, or `approvals:manage` capabilities, or decide pending human approval requests.
- **`agent`** (`PrincipalType::Agent`): Autonomous agent runtime principal. An agent **never** inherits its owner's authority (`RoleTemplate::Owner`), cannot hold `security:manage`, `credentials:manage`, or `approvals:manage`, cannot delete/archive memories directly, and cannot approve its own or other requests.
- **`service`** (`PrincipalType::Service`): Internal infrastructure or worker principal (e.g., `indexing:read`, `indexing:reindex`). Service principals are blocked from human memory/review governance decisions.

When client authentication is active (`PALLAVI_AUTH_ENABLED=true`, default), caller identity is resolved strictly from verified bearer credentials. Arbitrary request-body identity fields (such as `reviewer_label`) are ignored for authenticated attribution; `ReviewActor::from_authenticated_principal` records `authenticated = true` and `actor_principal_id`, while historical M01–M05.3 `LocalDevReviewer` rows remain explicitly marked `actor_authenticated = FALSE`.

---

## 2. Opaque API Token Cryptography & Storage

PALLAVI issues opaque bearer tokens (`plv_tok_<64 hex chars>`) generated from 256 bits of OS CSPRNG entropy (`getrandom`):

- **Why SHA-256 Is Used**: Because tokens carry 256 bits (`2^256`) of uniform random entropy rather than low-entropy human-chosen passwords, SHA-256 resists offline brute-force and rainbow-table attacks without imposing slow password-KDF (`argon2`/`bcrypt`) latency on every HTTP request.
- **Storage & Redaction**: Plaintext tokens are returned **once** upon creation or rotation (never persisted in PostgreSQL, logs, or `Debug` output). PostgreSQL stores only `token_prefix` (non-secret display identifier) and lowercase hex SHA-256 `token_hash`.
- **Constant-Time Verification**: `verify_api_token_hash` computes the SHA-256 digest of the incoming bearer token and compares 32-byte digests with `subtle::ConstantTimeEq::ct_eq`.
- **Lifecycle**: Credentials support optional expiration (`PALLAVI_AUTH_TOKEN_TTL`), last-used timestamp tracking, immediate revocation, and atomic rotation (`status = 'rotated'` linking `rotated_to_credential_id`).

---

## 3. Initial Owner Bootstrap & Fail-Closed Configuration

- **No Public Admin Registration**: There is no unauthenticated HTTP endpoint to create an Owner or register administrators.
- **CLI Bootstrap**: `.\scripts\bootstrap-owner.ps1` invokes `cargo run -p pallavi-cli -- bootstrap-owner`, which verifies `PALLAVI_BOOTSTRAP_MODE=cli_only` and executes a serializable PostgreSQL check against the partial unique index `idx_principals_single_bootstrap_owner`. Repeated invocations return `already_bootstrapped` without overwriting existing credentials.
- **Fail-Closed Validation**: `AppConfig` rejects `PALLAVI_AUTH_ENABLED=false` outside `development` mode or whenever `API_HOST` is not a loopback address (`127.0.0.1`, `localhost`, `::1`).
- **Internal Service Separation**: `AI_WORKER_INTERNAL_TOKEN` (`x-internal-service-token`) strictly authenticates Rust Core API ↔ Python AI Worker calls and remains completely separate from client API bearer tokens.

---

## 4. Append-Only Security Audit Log

All authentication attempts, authorization denials, approval requests/decisions/consumptions, credential lifecycle operations, and principal capability mutations are recorded in `security_audit_events`.

A PostgreSQL trigger (`trg_security_audit_events_immutable` executing `pallavi_forbid_audit_mutation()`) blocks all `UPDATE` and `DELETE` operations on `security_audit_events`. Plaintext tokens and sensitive secrets are never stored in audit records.
