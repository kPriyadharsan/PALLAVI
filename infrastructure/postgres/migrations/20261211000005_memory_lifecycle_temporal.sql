-- PALLAVI Milestone 05.1: Memory Lifecycle & Temporal Versioning
-- Forward-only migration extending authoritative `memories` with valid-time,
-- transaction-time, lifecycle states, and race-free version chain integrity.

ALTER TABLE memories
    ADD COLUMN IF NOT EXISTS lifecycle_status VARCHAR(32) NOT NULL DEFAULT 'active',
    ADD COLUMN IF NOT EXISTS lineage_id UUID NULL,
    ADD COLUMN IF NOT EXISTS version INTEGER NOT NULL DEFAULT 1,
    ADD COLUMN IF NOT EXISTS supersedes_memory_id UUID NULL REFERENCES memories (id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS superseded_by_memory_id UUID NULL REFERENCES memories (id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ADD COLUMN IF NOT EXISTS valid_from TIMESTAMPTZ NULL,
    ADD COLUMN IF NOT EXISTS valid_until TIMESTAMPTZ NULL,
    ADD COLUMN IF NOT EXISTS superseded_at TIMESTAMPTZ NULL,
    ADD COLUMN IF NOT EXISTS archived_at TIMESTAMPTZ NULL,
    ADD COLUMN IF NOT EXISTS supersession_reason TEXT NULL;

-- Backfill existing Milestone 01-04 records cleanly as active version 1 with matching recorded_at.
UPDATE memories
SET
    lineage_id = id,
    recorded_at = created_at
WHERE lineage_id IS NULL;

ALTER TABLE memories
    ALTER COLUMN lineage_id SET NOT NULL;

ALTER TABLE memories
    DROP CONSTRAINT IF EXISTS memories_lifecycle_status_check,
    ADD CONSTRAINT memories_lifecycle_status_check CHECK (
        lifecycle_status IN ('active', 'superseded', 'archived')
    );

ALTER TABLE memories
    DROP CONSTRAINT IF EXISTS memories_version_check,
    ADD CONSTRAINT memories_version_check CHECK (version >= 1);

ALTER TABLE memories
    DROP CONSTRAINT IF EXISTS memories_no_self_supersede_check,
    ADD CONSTRAINT memories_no_self_supersede_check CHECK (
        (supersedes_memory_id IS NULL OR supersedes_memory_id <> id)
        AND (superseded_by_memory_id IS NULL OR superseded_by_memory_id <> id)
    );

ALTER TABLE memories
    DROP CONSTRAINT IF EXISTS memories_valid_time_bounds_check,
    ADD CONSTRAINT memories_valid_time_bounds_check CHECK (
        valid_from IS NULL OR valid_until IS NULL OR valid_until >= valid_from
    );

ALTER TABLE memories
    DROP CONSTRAINT IF EXISTS memories_superseded_timestamp_check,
    ADD CONSTRAINT memories_superseded_timestamp_check CHECK (
        lifecycle_status <> 'superseded' OR superseded_at IS NOT NULL
    );

ALTER TABLE memories
    DROP CONSTRAINT IF EXISTS memories_archived_timestamp_check,
    ADD CONSTRAINT memories_archived_timestamp_check CHECK (
        lifecycle_status <> 'archived' OR archived_at IS NOT NULL
    );

-- Prevent concurrent updates from superseding the same memory version twice.
CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_unique_supersedes
    ON memories (supersedes_memory_id)
    WHERE supersedes_memory_id IS NOT NULL;

-- Enforce monotonic unique version numbers within a memory lineage chain.
CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_lineage_version
    ON memories (lineage_id, version);

-- Fast lookups for active memories, version history chains, and valid-time filtering.
CREATE INDEX IF NOT EXISTS idx_memories_lifecycle_active
    ON memories (lifecycle_status, created_at DESC)
    WHERE lifecycle_status = 'active';

CREATE INDEX IF NOT EXISTS idx_memories_lineage_order
    ON memories (lineage_id, version ASC, recorded_at ASC);

CREATE INDEX IF NOT EXISTS idx_memories_valid_time
    ON memories (valid_from, valid_until)
    WHERE valid_from IS NOT NULL OR valid_until IS NOT NULL;
