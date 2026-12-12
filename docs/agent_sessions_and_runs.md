# PALLAVI Agent Sessions, Runs & PostgreSQL Durability

## Authoritative Schema (`20261211000009_agent_runtime_harness.sql`)

| Table | Purpose | Key Integrity Invariants |
|---|---|---|
| `agent_definitions` | Registered agent definitions | Seeded with `agent_key = 'pallavi'`, `display_name = 'PALLAVI'` |
| `agent_sessions` | Principal-owned independent conversations | FK to `principals`; monotonic `next_message_sequence` |
| `agent_runs` | Persistent run lifecycle & worker lease metadata | Partial unique index `idx_agent_runs_single_active_per_session` (`queued`/`running`) |
| `agent_messages` | Session-scoped chronological turns (`user`, `assistant`, `system`, `tool`) | `UNIQUE (session_id, message_sequence)` + partial unique index `idx_agent_messages_unique_assistant_per_run` |
| `agent_run_events` | Immutable monotonic execution log per run | `UNIQUE (run_id, sequence_number)` for exact SSE `Last-Event-ID` replay |
| `agent_run_checkpoints` | Versioned execution phase & cursor snapshots | `run_created`, `input_persisted`, `context_prepared`, `model_request_started`, `model_streaming`, `run_completed`, `run_failed`, `run_cancelled`, `run_interrupted` |

## Run State Transitions (`AgentRunStatus`)

- `queued` -> `running` | `failed` | `cancelled` | `interrupted`
- `running` -> `completed` | `failed` | `cancelled` | `interrupted`
- `interrupted` -> `queued` (via `POST /api/v1/agent/runs/{run_id}/resume`, incrementing `attempt_number`) | `cancelled`
- Terminal states (`completed`, `failed`, `cancelled`) never transition back to active states.

## Sequential Concurrency, Cancellation & Resume Guarantees

- Attempting `POST /api/v1/agent/sessions/{session_id}/runs` while the session has a `queued` or `running` run returns `409 Conflict` (`idx_agent_runs_single_active_per_session`).
- Passing `Idempotency-Key` scopes uniqueness to `(POST /api/v1/agent/sessions/{session_id}/runs:{principal_id}, idempotency_key)` and commits the `202 Accepted` response payload inside the same PostgreSQL transaction as user message + queued run creation (`complete_idempotency_tx`).
- Client HTTP/TCP disconnection never cancels an active run. Explicit cancellation (`POST /api/v1/agent/runs/{run_id}/cancel`) sets database state atomically and signals the active task's `watch::Sender<bool>`; `complete_run_with_assistant_message` refuses to finalize if status is no longer `running`.
- Resuming an interrupted run checks `get_assistant_message_for_run(run_id)` and relies on `idx_agent_messages_unique_assistant_per_run` so duplicate assistant replies cannot be persisted.
