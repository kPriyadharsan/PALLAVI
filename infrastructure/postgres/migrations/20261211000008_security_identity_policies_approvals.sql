-- PALLAVI Milestone 06: Security Harness, Principals, API Tokens, Approvals, and Append-Only Audit

-- 1. Persistent identity principals (human, agent, service).
CREATE TABLE IF NOT EXISTS principals (
    id UUID PRIMARY KEY,
    external_key VARCHAR(128) NOT NULL UNIQUE CHECK (char_length(btrim(external_key)) > 0),
    display_name VARCHAR(160) NOT NULL CHECK (char_length(btrim(display_name)) > 0),
    principal_type VARCHAR(32) NOT NULL CHECK (principal_type IN ('human', 'agent', 'service')),
    role_template VARCHAR(32) NOT NULL CHECK (
        role_template IN ('owner', 'human_user', 'agent', 'internal_service', 'custom')
    ),
    status VARCHAR(32) NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'suspended', 'revoked')),
    owner_principal_id UUID NULL REFERENCES principals(id) ON DELETE RESTRICT,
    is_bootstrap_owner BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (owner_principal_id IS NULL OR owner_principal_id <> id),
    CHECK (NOT is_bootstrap_owner OR (principal_type = 'human' AND role_template = 'owner'))
);

-- Enforce that at most one bootstrap owner principal can ever exist.
CREATE UNIQUE INDEX IF NOT EXISTS idx_principals_single_bootstrap_owner
    ON principals (is_bootstrap_owner)
    WHERE is_bootstrap_owner = TRUE;

CREATE INDEX IF NOT EXISTS idx_principals_type_status
    ON principals (principal_type, status);

CREATE TRIGGER trg_principals_updated_at
    BEFORE UPDATE ON principals
    FOR EACH ROW
    EXECUTE FUNCTION sallavi_set_updated_at();

-- 2. Explicit capability assignments per principal (default-deny).
CREATE TABLE IF NOT EXISTS principal_capabilities (
    principal_id UUID NOT NULL REFERENCES principals(id) ON DELETE CASCADE,
    capability VARCHAR(64) NOT NULL CHECK (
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
            'security:manage',
            'credentials:manage',
            'approvals:manage'
        )
    ),
    granted_by_principal_id UUID NULL REFERENCES principals(id) ON DELETE SET NULL,
    granted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (principal_id, capability)
);

-- 3. Opaque high-entropy API token credentials stored exclusively as SHA-256 hashes.
CREATE TABLE IF NOT EXISTS api_credentials (
    id UUID PRIMARY KEY,
    principal_id UUID NOT NULL REFERENCES principals(id) ON DELETE CASCADE,
    label VARCHAR(128) NOT NULL CHECK (char_length(btrim(label)) > 0),
    token_prefix VARCHAR(24) NOT NULL CHECK (char_length(btrim(token_prefix)) >= 8),
    token_hash CHAR(64) NOT NULL UNIQUE CHECK (char_length(token_hash) = 64),
    assigned_scopes JSONB NULL CHECK (assigned_scopes IS NULL OR jsonb_typeof(assigned_scopes) = 'array'),
    status VARCHAR(32) NOT NULL DEFAULT 'active' CHECK (
        status IN ('active', 'revoked', 'rotated', 'expired')
    ),
    expires_at TIMESTAMPTZ NULL,
    last_used_at TIMESTAMPTZ NULL,
    revoked_at TIMESTAMPTZ NULL,
    revoked_reason TEXT NULL,
    rotated_to_credential_id UUID NULL REFERENCES api_credentials(id) ON DELETE SET NULL,
    created_by_principal_id UUID NULL REFERENCES principals(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (rotated_to_credential_id IS NULL OR rotated_to_credential_id <> id)
);

CREATE INDEX IF NOT EXISTS idx_api_credentials_principal_status
    ON api_credentials (principal_id, status);

CREATE INDEX IF NOT EXISTS idx_api_credentials_prefix
    ON api_credentials (token_prefix);

-- 4. Single-use human approval requests bound to principal, action, resources, fingerprints, and payload hash.
CREATE TABLE IF NOT EXISTS approval_requests (
    id UUID PRIMARY KEY,
    requesting_principal_id UUID NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
    action VARCHAR(64) NOT NULL CHECK (char_length(btrim(action)) > 0),
    resource_kind VARCHAR(32) NOT NULL CHECK (char_length(btrim(resource_kind)) > 0),
    resource_ids JSONB NOT NULL CHECK (jsonb_typeof(resource_ids) = 'array'),
    expected_fingerprints JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(expected_fingerprints) = 'object'),
    payload_sha256 CHAR(64) NOT NULL CHECK (char_length(payload_sha256) = 64),
    reason TEXT NOT NULL CHECK (char_length(btrim(reason)) > 0),
    status VARCHAR(32) NOT NULL DEFAULT 'pending' CHECK (
        status IN ('pending', 'approved', 'rejected', 'expired', 'consumed')
    ),
    decided_by_principal_id UUID NULL REFERENCES principals(id) ON DELETE RESTRICT,
    decision_reason TEXT NULL,
    decided_at TIMESTAMPTZ NULL,
    consumed_at TIMESTAMPTZ NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_approval_requests_status_expires
    ON approval_requests (status, expires_at);

CREATE INDEX IF NOT EXISTS idx_approval_requests_requester_status
    ON approval_requests (requesting_principal_id, status, created_at DESC);

-- 5. Append-only security audit log (PostgreSQL trigger blocks UPDATE and DELETE).
CREATE TABLE IF NOT EXISTS security_audit_events (
    id UUID PRIMARY KEY,
    event_type VARCHAR(64) NOT NULL CHECK (char_length(btrim(event_type)) > 0),
    outcome VARCHAR(32) NOT NULL CHECK (outcome IN ('success', 'denied', 'failed', 'required')),
    principal_id UUID NULL,
    principal_type VARCHAR(32) NULL,
    credential_id UUID NULL,
    action VARCHAR(64) NULL,
    resource_kind VARCHAR(32) NULL,
    resource_id VARCHAR(128) NULL,
    approval_id UUID NULL,
    reason TEXT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_security_audit_events_created
    ON security_audit_events (created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_security_audit_events_principal
    ON security_audit_events (principal_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_security_audit_events_type
    ON security_audit_events (event_type, outcome, created_at DESC);

CREATE OR REPLACE FUNCTION pallavi_forbid_audit_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'security_audit_events is append-only and cannot be modified or deleted';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_security_audit_events_immutable ON security_audit_events;
CREATE TRIGGER trg_security_audit_events_immutable
    BEFORE UPDATE OR DELETE ON security_audit_events
    FOR EACH ROW
    EXECUTE FUNCTION pallavi_forbid_audit_mutation();

-- 6. Preserve unauthenticated LocalDevReviewer history while tracking authenticated principal identity on new review records.
ALTER TABLE memory_reviews
    ADD COLUMN IF NOT EXISTS actor_principal_id UUID NULL REFERENCES principals(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS actor_authenticated BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE memory_relationships
    ADD COLUMN IF NOT EXISTS actor_principal_id UUID NULL REFERENCES principals(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS actor_authenticated BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE memory_review_decisions
    ADD COLUMN IF NOT EXISTS actor_principal_id UUID NULL REFERENCES principals(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS actor_authenticated BOOLEAN NOT NULL DEFAULT FALSE;
