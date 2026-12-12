# PALLAVI Agent Runtime Supervisor & Context Compilation

## Overview

`AgentRuntimeSupervisor` (`crates/application/src/agent.rs`) orchestrates run scheduling, concurrency limiting, context compilation, streaming consumption, coalesced database checkpointing, heartbeats, cancellation, and restart recovery.

## Execution Lifecycle

1. **Run Creation (`start_run`)**:
   - Enforces `AgentRunCreate`, verifies session ownership and `AgentSessionStatus::Active`, validates input (`PALLAVI_AGENT_MAX_INPUT_CHARS`), and verifies `model_provider.health().await.configured`.
   - Calls `PgAgentRuntimeStore::create_queued_run` inside one PostgreSQL transaction to persist `agent_runs` (`status = 'queued'`), user `agent_messages`, `run.queued` event, `input_persisted` checkpoint, and optional fenced `Idempotency-Key` response (`ingestion_requests`).
2. **Global Concurrency (`PALLAVI_AGENT_MAX_CONCURRENT_RUNS`, default `1`)**:
   - Spawned run tasks acquire a `tokio::sync::Semaphore` permit before calling `claim_queued_run`.
3. **Context Compilation (`AgentContextCompiler`)**:
   - Combines trusted neutral instructions (`llm/prompts/agent_runtime_v1.txt`) with relevant personal memories from M04 `AssembleContextUseCase` wrapped inside `<retrieved_memories_untrusted>...</retrieved_memories_untrusted>` boundaries.
   - If memory search/context assembly fails: returns `ApplicationError` when `PALLAVI_AGENT_REQUIRE_MEMORY_CONTEXT=true`, or logs a warning and continues with `memory_context_status = "skipped_unavailable"` when `false` (default).
   - Appends strictly chronological messages scoped to `run.session_id` (`PALLAVI_AGENT_HISTORY_LIMIT`, default `30`). Conversation turns are NOT automatically written into long-term `memories`.
4. **Heartbeats & Coalesced Persistence**:
   - While streaming, `consume_model_stream` updates `last_heartbeat_at` every `PALLAVI_AGENT_HEARTBEAT_SECS` (default `10`s) and flushes buffered `message.delta` chunks to PostgreSQL (`agent_run_events`) every `PALLAVI_AGENT_DELTA_FLUSH_MS` (default `100`ms) or `512` bytes.
5. **Startup & Shutdown Recovery**:
   - On `pallavi-api` startup, `recover_on_startup()` transitions stale `running` runs (`last_heartbeat_at IS NULL OR last_heartbeat_at < NOW() - PALLAVI_AGENT_RECOVERY_STALE_AFTER_SECS`) to `interrupted`, emits `run.interrupted`, and re-enqueues unfinished `queued` runs.
   - On graceful server shutdown, `supervisor.shutdown()` signals active tasks to persist partial state cleanly as `interrupted` without forging completion.

## Environment Variables

See [`.env.example`](../.env.example) under Milestone 07.1 (`PALLAVI_AGENT_RUNTIME_ENABLED`, `PALLAVI_AGENT_MAX_CONCURRENT_RUNS`, `PALLAVI_AGENT_MAX_ACTIVE_RUNS_PER_SESSION`, `PALLAVI_AGENT_MAX_INPUT_CHARS`, `PALLAVI_AGENT_HISTORY_LIMIT`, `PALLAVI_AGENT_RUN_TIMEOUT_SECS`, `PALLAVI_AGENT_HEARTBEAT_SECS`, `PALLAVI_AGENT_RECOVERY_STALE_AFTER_SECS`, `PALLAVI_AGENT_DELTA_FLUSH_MS`, `PALLAVI_AGENT_REQUIRE_MEMORY_CONTEXT`).
