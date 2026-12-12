-- PALLAVI Milestone 07.1: Durable Agent Harness, Sessions, Sequential Runs, Streaming Events & Checkpoints

-- 1. Extend M06 principal capability catalog with granular Agent Runtime scopes (forward-only constraint update).
ALTER TABLE principal_capabilities
    DROP CONSTRAINT IF EXISTS principal_capabilities_capability_check;

ALTER TABLE principal_capabilities
    ADD CONSTRAINT principal_capabilities_capability_check CHECK (
        capability IN (
            'memory:read',
            'memory:search',
            'memory:create',
            'memory:version',
            'memory:archive',
            'memory:delete',
            'review:read',
            'review:create',
            'review:decide',
            'context:assemble',
            'indexing:read',
            'indexing:reindex',
            'agent:execute',
            'agent:delegate',
            'agent:session:create',
            'agent:session:read',
            'agent:run:create',
            'agent:run:read',
            'agent:run:cancel',
            'agent:run:resume',
            'security:manage',
            'credentials:manage',
            'approvals:manage'
        )
    );

-- Backfill new agent runtime capabilities onto existing human Owner and HumanUser principals only.
-- Existing 'agent', 'internal_service', and 'custom' principals keep strict least-privilege defaults.
INSERT INTO principal_capabilities (principal_id, capability)
SELECT p.id, c.cap
FROM principals p
CROSS JOIN (
    VALUES
        ('agent:session:create'),
        ('agent:session:read'),
        ('agent:run:create'),
        ('agent:run:read'),
        ('agent:run:cancel'),
        ('agent:run:resume')
) AS c(cap)
WHERE p.role_template IN ('owner', 'human_user')
ON CONFLICT (principal_id, capability) DO NOTHING;

-- 2. Stable agent registry (initial runtime placeholder for PALLAVI; personality deferred to M07.2).
CREATE TABLE IF NOT EXISTS agent_definitions (
    id UUID PRIMARY KEY,
    agent_key VARCHAR(64) NOT NULL UNIQUE CHECK (char_length(btrim(agent_key)) > 0),
    display_name VARCHAR(120) NOT NULL CHECK (char_length(btrim(display_name)) > 0),
    status VARCHAR(32) NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'disabled')),
    config_version INTEGER NOT NULL DEFAULT 1 CHECK (config_version >= 1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TRIGGER trg_agent_definitions_updated_at
    BEFORE UPDATE ON agent_definitions
    FOR EACH ROW
    EXECUTE FUNCTION sallavi_set_updated_at();

INSERT INTO agent_definitions (id, agent_key, display_name, status, config_version)
VALUES (
    '0195a7a0-7c1b-4d62-b2f0-000000000001'::uuid,
    'pallavi',
    'PALLAVI',
    'active',
    1
)
ON CONFLICT (agent_key) DO NOTHING;

-- 3. Principal-owned independent conversation sessions.
CREATE TABLE IF NOT EXISTS agent_sessions (
    id UUID PRIMARY KEY,
    principal_id UUID NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
    agent_definition_id UUID NOT NULL REFERENCES agent_definitions(id) ON DELETE RESTRICT,
    title VARCHAR(200) NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'closed')),
    next_message_sequence BIGINT NOT NULL DEFAULT 1 CHECK (next_message_sequence >= 1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_activity_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_sessions_principal_activity
    ON agent_sessions (principal_id, last_activity_at DESC, id DESC);

CREATE TRIGGER trg_agent_sessions_updated_at
    BEFORE UPDATE ON agent_sessions
    FOR EACH ROW
    EXECUTE FUNCTION sallavi_set_updated_at();

-- 4. Durable agent runs executing sequentially within a session.
CREATE TABLE IF NOT EXISTS agent_runs (
    id UUID PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES agent_sessions(id) ON DELETE CASCADE,
    requesting_principal_id UUID NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
    agent_definition_id UUID NOT NULL REFERENCES agent_definitions(id) ON DELETE RESTRICT,
    status VARCHAR(32) NOT NULL CHECK (
        status IN ('queued', 'running', 'completed', 'failed', 'cancelled', 'interrupted')
    ),
    provider VARCHAR(64) NOT NULL CHECK (char_length(btrim(provider)) > 0),
    model VARCHAR(128) NOT NULL CHECK (char_length(btrim(model)) > 0),
    attempt_number INTEGER NOT NULL DEFAULT 1 CHECK (attempt_number >= 1),
    worker_instance_id VARCHAR(128) NULL,
    next_event_sequence BIGINT NOT NULL DEFAULT 1 CHECK (next_event_sequence >= 1),
    last_heartbeat_at TIMESTAMPTZ NULL,
    started_at TIMESTAMPTZ NULL,
    completed_at TIMESTAMPTZ NULL,
    failure_code VARCHAR(64) NULL,
    failure_message TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Database-level guarantee preventing two active/queued runs in the same session concurrently.
CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_runs_single_active_per_session
    ON agent_runs (session_id)
    WHERE status IN ('queued', 'running');

CREATE INDEX IF NOT EXISTS idx_agent_runs_session_created
    ON agent_runs (session_id, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_agent_runs_status_heartbeat
    ON agent_runs (status, last_heartbeat_at);

CREATE TRIGGER trg_agent_runs_updated_at
    BEFORE UPDATE ON agent_runs
    FOR EACH ROW
    EXECUTE FUNCTION sallavi_set_updated_at();

-- 5. Session-scoped sequential messages strictly isolated by session_id.
CREATE TABLE IF NOT EXISTS agent_messages (
    id UUID PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES agent_sessions(id) ON DELETE CASCADE,
    run_id UUID NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    attempt_number INTEGER NOT NULL DEFAULT 1 CHECK (attempt_number >= 1),
    role VARCHAR(32) NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
    content TEXT NOT NULL CHECK (char_length(btrim(content)) > 0),
    message_sequence BIGINT NOT NULL CHECK (message_sequence >= 1),
    provider VARCHAR(64) NULL,
    model VARCHAR(128) NULL,
    input_tokens INTEGER NULL CHECK (input_tokens IS NULL OR input_tokens >= 0),
    output_tokens INTEGER NULL CHECK (output_tokens IS NULL OR output_tokens >= 0),
    finish_reason VARCHAR(64) NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (session_id, message_sequence)
);

-- Guarantee at most one completed assistant reply per run_id even across resume attempts.
CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_messages_unique_assistant_per_run
    ON agent_messages (run_id)
    WHERE role = 'assistant';

CREATE INDEX IF NOT EXISTS idx_agent_messages_session_seq
    ON agent_messages (session_id, message_sequence ASC);

-- 6. Immutable run-scoped SSE/execution event log supporting Last-Event-ID replay.
CREATE TABLE IF NOT EXISTS agent_run_events (
    id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    sequence_number BIGINT NOT NULL CHECK (sequence_number >= 1),
    event_type VARCHAR(64) NOT NULL CHECK (
        event_type IN (
            'run.queued',
            'run.started',
            'run.resumed',
            'message.started',
            'message.delta',
            'message.completed',
            'run.completed',
            'run.failed',
            'run.cancelled',
            'run.interrupted',
            'run.unsupported_output'
        )
    ),
    payload JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(payload) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, sequence_number)
);

CREATE INDEX IF NOT EXISTS idx_agent_run_events_replay
    ON agent_run_events (run_id, sequence_number ASC);

-- 7. Versioned checkpoints for crash/restart durability and safe resumability.
CREATE TABLE IF NOT EXISTS agent_run_checkpoints (
    id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    attempt_number INTEGER NOT NULL CHECK (attempt_number >= 1),
    checkpoint_version INTEGER NOT NULL DEFAULT 1 CHECK (checkpoint_version >= 1),
    execution_phase VARCHAR(64) NOT NULL CHECK (
        execution_phase IN (
            'run_created',
            'input_persisted',
            'context_prepared',
            'model_request_started',
            'model_streaming',
            'assistant_message_persisted',
            'run_completed',
            'run_failed',
            'run_cancelled',
            'run_interrupted'
        )
    ),
    last_event_sequence BIGINT NOT NULL CHECK (last_event_sequence >= 0),
    message_cursor BIGINT NOT NULL CHECK (message_cursor >= 0),
    state_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(state_snapshot) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_run_checkpoints_latest
    ON agent_run_checkpoints (run_id, created_at DESC, id DESC);
