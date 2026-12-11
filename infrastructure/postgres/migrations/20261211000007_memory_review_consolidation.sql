-- PALLAVI Milestone 05.3: Memory Review, Audit History, and Duplicate Relationships

-- 1. Persistent review suggestions connecting M05.2 analysis to explicit resolution decisions.
CREATE TABLE IF NOT EXISTS memory_reviews (
    id UUID PRIMARY KEY,
    pair_low_memory_id UUID NULL REFERENCES memories(id) ON DELETE SET NULL,
    pair_high_memory_id UUID NULL REFERENCES memories(id) ON DELETE SET NULL,
    target_memory_id UUID NULL REFERENCES memories(id) ON DELETE SET NULL,
    candidate_memory_id UUID NULL REFERENCES memories(id) ON DELETE SET NULL,
    target_version INTEGER NOT NULL CHECK (target_version >= 1),
    candidate_version INTEGER NOT NULL CHECK (candidate_version >= 1),
    target_fingerprint VARCHAR(64) NOT NULL CHECK (char_length(target_fingerprint) = 64),
    candidate_fingerprint VARCHAR(64) NOT NULL CHECK (char_length(candidate_fingerprint) = 64),
    classification VARCHAR(48) NOT NULL CHECK (
        classification IN (
            'exact_duplicate',
            'semantic_duplicate',
            'potential_duplicate',
            'potential_conflict',
            'historical_change',
            'related_information',
            'insufficient_evidence',
            'unrelated'
        )
    ),
    confidence VARCHAR(32) NOT NULL CHECK (
        confidence IN ('high', 'medium', 'low', 'uncertain')
    ),
    temporal_relationship VARCHAR(32) NOT NULL CHECK (
        temporal_relationship IN (
            'same_period',
            'overlapping_periods',
            'disjoint_periods',
            'lineage_superseded',
            'historical_archived',
            'unknown'
        )
    ),
    recommended_action VARCHAR(48) NOT NULL CHECK (
        recommended_action IN (
            'confirm_duplicate',
            'create_new_version',
            'preserve_both',
            'archive_candidate',
            'review',
            'dismiss',
            'no_action'
        )
    ),
    analysis_reason TEXT NOT NULL CHECK (char_length(btrim(analysis_reason)) > 0),
    evidence JSONB NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(evidence) = 'array'),
    status VARCHAR(32) NOT NULL CHECK (
        status IN ('pending', 'confirmed', 'dismissed', 'resolved', 'stale')
    ),
    decision VARCHAR(48) NULL CHECK (
        decision IS NULL OR decision IN (
            'confirmed_duplicate',
            'potential_conflict_confirmed',
            'historical_change_confirmed',
            'preserve_both',
            'dismissed',
            'archive_redundant_memory',
            'create_new_version'
        )
    ),
    decision_reason TEXT NULL,
    actor_id VARCHAR(128) NULL,
    actor_kind VARCHAR(32) NULL CHECK (
        actor_kind IS NULL OR actor_kind IN ('local_dev_reviewer', 'human_user', 'agent_system')
    ),
    decided_at TIMESTAMPTZ NULL,
    resulting_relationship_id UUID NULL,
    resulting_version_memory_id UUID NULL REFERENCES memories(id) ON DELETE SET NULL,
    archived_memory_id UUID NULL REFERENCES memories(id) ON DELETE SET NULL,
    version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
    stale_reason TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (
        pair_low_memory_id IS NULL
        OR pair_high_memory_id IS NULL
        OR pair_low_memory_id < pair_high_memory_id
    ),
    CHECK (
        target_memory_id IS NULL
        OR candidate_memory_id IS NULL
        OR target_memory_id <> candidate_memory_id
    )
);

-- Prevent duplicate pending reviews for the exact same ordered pair and fingerprints.
CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_reviews_unique_pending_pair
    ON memory_reviews (pair_low_memory_id, pair_high_memory_id, target_fingerprint, candidate_fingerprint)
    WHERE status = 'pending'
      AND pair_low_memory_id IS NOT NULL
      AND pair_high_memory_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_memory_reviews_pair_status
    ON memory_reviews (pair_low_memory_id, pair_high_memory_id, status);

CREATE INDEX IF NOT EXISTS idx_memory_reviews_status_created
    ON memory_reviews (status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_memory_reviews_target
    ON memory_reviews (target_memory_id);

CREATE INDEX IF NOT EXISTS idx_memory_reviews_candidate
    ON memory_reviews (candidate_memory_id);

CREATE TRIGGER trg_memory_reviews_updated_at
    BEFORE UPDATE ON memory_reviews
    FOR EACH ROW
    EXECUTE FUNCTION sallavi_set_updated_at();

-- 2. Durable duplicate relationships stored independently from M05.1 temporal supersession chains.
CREATE TABLE IF NOT EXISTS memory_relationships (
    id UUID PRIMARY KEY,
    canonical_memory_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    duplicate_memory_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    relationship_type VARCHAR(32) NOT NULL CHECK (relationship_type IN ('duplicate')),
    source_review_id UUID NULL REFERENCES memory_reviews(id) ON DELETE SET NULL,
    decision VARCHAR(48) NOT NULL CHECK (
        decision IN ('confirmed_duplicate', 'archive_redundant_memory')
    ),
    explanation TEXT NULL,
    actor_id VARCHAR(128) NOT NULL CHECK (char_length(btrim(actor_id)) > 0),
    actor_kind VARCHAR(32) NOT NULL CHECK (
        actor_kind IN ('local_dev_reviewer', 'human_user', 'agent_system')
    ),
    confirmed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (canonical_memory_id <> duplicate_memory_id)
);

-- Prevent reversed pairs (A,B) vs (B,A) or multiple contradictory links for the same unordered pair.
CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_relationships_unique_pair
    ON memory_relationships (
        LEAST(canonical_memory_id, duplicate_memory_id),
        GREATEST(canonical_memory_id, duplicate_memory_id)
    );

CREATE INDEX IF NOT EXISTS idx_memory_relationships_canonical
    ON memory_relationships (canonical_memory_id);

CREATE INDEX IF NOT EXISTS idx_memory_relationships_duplicate
    ON memory_relationships (duplicate_memory_id);

ALTER TABLE memory_reviews
    DROP CONSTRAINT IF EXISTS fk_memory_reviews_relationship;

ALTER TABLE memory_reviews
    ADD CONSTRAINT fk_memory_reviews_relationship
    FOREIGN KEY (resulting_relationship_id)
    REFERENCES memory_relationships(id)
    ON DELETE SET NULL;

-- 3. Append-only audit log preserving every review lifecycle event and resolution history.
CREATE TABLE IF NOT EXISTS memory_review_decisions (
    id UUID PRIMARY KEY,
    review_id UUID NOT NULL REFERENCES memory_reviews(id) ON DELETE CASCADE,
    event_kind VARCHAR(32) NOT NULL CHECK (
        event_kind IN (
            'created',
            'confirmed',
            'dismissed',
            'resolved',
            'stale',
            'archived',
            'version_created'
        )
    ),
    previous_status VARCHAR(32) NULL,
    new_status VARCHAR(32) NOT NULL CHECK (
        new_status IN ('pending', 'confirmed', 'dismissed', 'resolved', 'stale')
    ),
    decision VARCHAR(48) NULL,
    reason TEXT NULL,
    actor_id VARCHAR(128) NOT NULL,
    actor_kind VARCHAR(32) NOT NULL,
    target_fingerprint VARCHAR(64) NOT NULL,
    candidate_fingerprint VARCHAR(64) NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memory_review_decisions_review_order
    ON memory_review_decisions (review_id, created_at ASC, id ASC);
