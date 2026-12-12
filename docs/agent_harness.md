# PALLAVI Agent Harness (Milestone 07.1)

## Purpose & Architectural Decisions

Milestone 07.1 introduces PALLAVI's integrated Agent Harness inside the existing Rust Axum API (`apps/api`, `crates/domain/src/agent.rs`, `crates/application/src/agent.rs`, `crates/infrastructure/src/postgres/agent.rs`), keeping PostgreSQL as the authoritative state store and `apps/ai-worker` strictly focused on local `BAAI/bge-m3` / `BAAI/bge-reranker-v2-m3` inference.

| Area | Decision | Implementation Anchor |
|---|---|---|
| Runtime Deployment | Integrated inside `pallavi-api` (`tokio::spawn` supervised tasks) | `apps/api/src/main.rs` |
| Sessions | Independent per-principal sessions | `agent_sessions` table + `AgentSessionManager` |
| Execution | Sequential (`<= 1` active run/session); configurable global cap (default `1`) | `idx_agent_runs_single_active_per_session` + `Semaphore` |
| LLM Provider | Native Google Gemini REST / SSE via `ModelProvider` trait | `crates/infrastructure/src/llm/gemini.rs` |
| Response Streaming | SSE (`text/event-stream`) with `Last-Event-ID` cursor replay | `GET /api/v1/agent/runs/{run_id}/events` |
| Authorization | M06 `PolicyEngine` + `require_authenticated_caller` | `crates/domain/src/security.rs`, `apps/api/src/routes/agent.rs` |

## Security Capabilities & Ownership Boundaries

Six fine-grained capabilities extend M06 `Capability` & `PolicyAction` (granted by default to `RoleTemplate::Owner` and `RoleTemplate::HumanUser`, excluded from `RoleTemplate::InternalService` so internal worker tokens cannot hijack user chat sessions):

- `agent:session:create`, `agent:session:read`
- `agent:run:create`, `agent:run:read`, `agent:run:cancel`, `agent:run:resume`

Every session and run operation validates BOTH capability authorization via `PolicyEngine::evaluate` AND exact resource ownership (`session.principal_id == caller.principal_id`, `run.requesting_principal_id == caller.principal_id`), logging denied access attempts to `security_audit_events`.

## Scope Boundaries (Deferred by Design)

M07.1 executes **one model response per run** using the neutral base prompt [`llm/prompts/agent_runtime_v1.txt`](../llm/prompts/agent_runtime_v1.txt). The following remain deferred to later milestones:

- **M07.2**: PALLAVI identity & personality configuration (pending explicit owner interview).
- **M07.3–M07.4**: Multi-step planner loop and built-in tool execution (`functionCall` / `executableCode` parts are safely blocked via `run.unsupported_output` in M07.1).
- **M07.5–M07.7**: Skills, lifecycle hooks, MCP servers/clients, and subagents.
