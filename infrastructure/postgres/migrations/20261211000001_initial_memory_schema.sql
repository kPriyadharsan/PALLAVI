-- SALLAVI Milestone 01: Authoritative Memory Schema
-- PostgreSQL 16/17+ compatible; executed via SQLx migrations.

CREATE OR REPLACE FUNCTION sallavi_set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TABLE IF NOT EXISTS memory_sources (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_kind VARCHAR(64) NOT NULL CHECK (
        source_kind IN (
            'conversation',
            'document',
            'observation',
            'tool_output',
            'manual',
            'system'
        )
    ),
    uri TEXT NULL,
    title TEXT NULL,
    external_ref VARCHAR(128) NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memory_sources_kind
    ON memory_sources (source_kind);

CREATE INDEX IF NOT EXISTS idx_memory_sources_external_ref
    ON memory_sources (external_ref)
    WHERE external_ref IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_memory_sources_created_at
    ON memory_sources (created_at DESC);

CREATE TRIGGER trg_memory_sources_updated_at
    BEFORE UPDATE ON memory_sources
    FOR EACH ROW
    EXECUTE FUNCTION sallavi_set_updated_at();

CREATE TABLE IF NOT EXISTS memories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    memory_type VARCHAR(64) NOT NULL CHECK (
        memory_type IN (
            'episodic',
            'semantic',
            'procedural',
            'preference',
            'fact',
            'working'
        )
    ),
    content TEXT NOT NULL CHECK (char_length(btrim(content)) > 0),
    source VARCHAR(128) NOT NULL CHECK (char_length(btrim(source)) > 0),
    source_id UUID NULL REFERENCES memory_sources (id) ON DELETE SET NULL,
    importance REAL NOT NULL DEFAULT 0.5 CHECK (importance >= 0.0 AND importance <= 1.0),
    confidence REAL NOT NULL DEFAULT 1.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memories_memory_type
    ON memories (memory_type);

CREATE INDEX IF NOT EXISTS idx_memories_source_id
    ON memories (source_id)
    WHERE source_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_memories_created_at
    ON memories (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_memories_importance
    ON memories (importance DESC);

CREATE INDEX IF NOT EXISTS idx_memories_metadata_gin
    ON memories USING GIN (metadata);

CREATE TRIGGER trg_memories_updated_at
    BEFORE UPDATE ON memories
    FOR EACH ROW
    EXECUTE FUNCTION sallavi_set_updated_at();
