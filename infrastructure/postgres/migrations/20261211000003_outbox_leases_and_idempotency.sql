-- SALLAVI Milestone 02.1: Outbox Leases, Dead-Letter Handling, and Request Idempotency

-- 1. Harden outbox_events with lease ownership, expiration, bounded retries, and dead-letter status
ALTER TABLE outbox_events
    DROP CONSTRAINT IF EXISTS outbox_events_status_check;

ALTER TABLE outbox_events
    ADD CONSTRAINT outbox_events_status_check CHECK (
        status IN ('pending', 'processing', 'processed', 'failed', 'dead_letter')
    );

ALTER TABLE outbox_events
    ADD COLUMN IF NOT EXISTS max_attempts INTEGER NOT NULL DEFAULT 5 CHECK (max_attempts >= 1),
    ADD COLUMN IF NOT EXISTS locked_by VARCHAR(128) NULL,
    ADD COLUMN IF NOT EXISTS locked_until TIMESTAMPTZ NULL;

CREATE INDEX IF NOT EXISTS idx_outbox_events_expired_leases
    ON outbox_events (locked_until ASC)
    WHERE status = 'processing' AND locked_until IS NOT NULL;

-- 2. Request-level idempotency store for POST /api/v1/memories and POST /api/v1/memories/ingest
CREATE TABLE IF NOT EXISTS ingestion_requests (
    endpoint VARCHAR(64) NOT NULL CHECK (char_length(btrim(endpoint)) > 0),
    idempotency_key VARCHAR(255) NOT NULL CHECK (char_length(btrim(idempotency_key)) > 0),
    request_hash VARCHAR(64) NOT NULL CHECK (char_length(request_hash) = 64),
    status VARCHAR(32) NOT NULL CHECK (status IN ('in_progress', 'completed', 'failed')),
    response_status INTEGER NULL,
    response_body JSONB NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL DEFAULT (NOW() + INTERVAL '24 hours'),
    PRIMARY KEY (endpoint, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_ingestion_requests_expires_at
    ON ingestion_requests (expires_at ASC);

CREATE TRIGGER trg_ingestion_requests_updated_at
    BEFORE UPDATE ON ingestion_requests
    FOR EACH ROW
    EXECUTE FUNCTION sallavi_set_updated_at();
