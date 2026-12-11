-- SALLAVI Milestone 02.2: Crash-Safe Idempotency Leases & Fencing Tokens

ALTER TABLE ingestion_requests
    ADD COLUMN IF NOT EXISTS owner_id VARCHAR(128) NULL,
    ADD COLUMN IF NOT EXISTS fencing_token BIGINT NOT NULL DEFAULT 0 CHECK (fencing_token >= 0),
    ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ NULL;

CREATE INDEX IF NOT EXISTS idx_ingestion_requests_abandoned_leases
    ON ingestion_requests (lease_expires_at ASC)
    WHERE status = 'in_progress' AND lease_expires_at IS NOT NULL;
