-- PALLAVI Milestone 05.1: Widen idempotency endpoint column for parameterized
-- memory version routes (`POST /api/v1/memories/{uuid}/versions` is 67 chars > VARCHAR(64)).
ALTER TABLE ingestion_requests
    ALTER COLUMN endpoint TYPE VARCHAR(128);
