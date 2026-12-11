# PALLAVI - Safe Development Test-Fixture Audit & Cleanup (Dry-Run Default)
#
# By default, this script operates strictly READ-ONLY (-DryRun semantics) and classifies
# PostgreSQL and Qdrant records using corroborating structural provenance (NEVER content heuristics alone).
# Persistent cleanup requires BOTH `-Execute` AND `-ConfirmDatabase <actual_dev_db>` plus explicit prompt confirmation.
param(
    [switch]$Execute,
    [string]$ConfirmDatabase = "",
    [switch]$IncludeOutboxHistory
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Get-DotEnvValue {
    param(
        [string]$FilePath,
        [string]$Key,
        [string]$Default = ""
    )
    if (-not (Test-Path $FilePath)) {
        return $Default
    }
    $pattern = "^\s*" + [regex]::Escape($Key) + "\s*=(.*)$"
    foreach ($line in Get-Content -Path $FilePath -Encoding UTF8) {
        if ($line -match $pattern) {
            $val = $Matches[1].Trim()
            if (-not [string]::IsNullOrWhiteSpace($val)) {
                return $val
            }
        }
    }
    return $Default
}

function Invoke-DevPsqlLines {
    param(
        [string]$PgUser,
        [string]$PgPass,
        [string]$DevDb,
        [string]$Sql
    )
    $raw = docker compose exec -T -e PGPASSWORD=$PgPass postgres psql -U $PgUser -d $DevDb -At -F "|" -c $Sql
    if ($LASTEXITCODE -ne 0) {
        Write-Error "PostgreSQL query failed against '$DevDb'."
    }
    return @($raw | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
}

if (-not (Test-Path ".env")) {
    Write-Error "Missing .env in repository root."
}

$pgUser = Get-DotEnvValue -FilePath ".env" -Key "POSTGRES_USER" -Default "pallavi"
$pgPass = Get-DotEnvValue -FilePath ".env" -Key "POSTGRES_PASSWORD" -Default ""
$devDb = Get-DotEnvValue -FilePath ".env" -Key "POSTGRES_DB" -Default "pallavi_memory"
$qdrantHttpPort = Get-DotEnvValue -FilePath ".env" -Key "QDRANT_HTTP_PORT" -Default "6333"
$devCollection = Get-DotEnvValue -FilePath ".env" -Key "QDRANT_COLLECTION_NAME" -Default "pallavi_memories"

if ([string]::IsNullOrWhiteSpace($pgPass)) {
    Write-Error "POSTGRES_PASSWORD missing in .env."
}

Write-Host "=== PALLAVI Safe Development Fixture Audit ==="
Write-Host ("Mode:              {0}" -f $(if ($Execute) { "EXECUTE (requires confirmation)" } else { "DRY-RUN (read-only)" }))
Write-Host "Target Dev DB:     $devDb"
Write-Host "Qdrant Collection: $devCollection"
Write-Host ""

# Explicit audited UUIDs from historical qdrant_semantic test runs on shared dev DB
# (classified by exact historical IDs rather than generic content pattern matching).
$auditedQdrantSemanticMemoryIds = @(
    "991aef30-9f80-4d0d-9d89-b0f8e3eba72f",
    "23935f52-1f83-428c-bd89-0e233f0b5def",
    "3cff0b4f-5952-4be2-b4e0-f88d58070547",
    "6577c574-92bb-4ef6-987e-a4f00bdffe03"
)
$auditedCsv = ($auditedQdrantSemanticMemoryIds | ForEach-Object { "'$_'" }) -join ","

# 1. Classify memories using structural provenance (memory_sources, ingestion_requests, explicit audited IDs)
$memRows = Invoke-DevPsqlLines -PgUser $pgUser -PgPass $pgPass -DevDb $devDb -Sql @"
SELECT
    m.id::text,
    COALESCE(
        CASE
            WHEN s.title = 'Integration test source' AND s.external_ref = 'it-001' AND COALESCE(s.metadata->>'test', '') = 'true'
                THEN 'source_provenance'
            WHEN EXISTS (
                SELECT 1 FROM ingestion_requests ir
                WHERE ir.idempotency_key ~ '^it-(atomic|conc|fence|rollback)-[0-9a-f-]+$'
                  AND ir.response_body->'memory'->>'id' = m.id::text
            ) THEN 'idempotency_fixture_link'
            WHEN m.id::text IN ($auditedCsv) THEN 'audited_qdrant_semantic_uuid'
            ELSE NULL
        END,
        'preserved_real_or_unclassified'
    ) AS classification,
    m.source,
    left(m.content, 55),
    m.created_at::text
FROM memories m
LEFT JOIN memory_sources s ON s.id = m.source_id
ORDER BY m.created_at;
"@

$fixtureMemoryIds = [System.Collections.Generic.List[string]]::new()
$preservedMemoryRows = [System.Collections.Generic.List[string]]::new()
Write-Host "[1/5] Memory classification (memories):"
foreach ($line in $memRows) {
    $parts = $line -split "\|", 5
    if ($parts[1] -eq "preserved_real_or_unclassified") {
        $preservedMemoryRows.Add($line)
    } else {
        $fixtureMemoryIds.Add($parts[0])
        Write-Host ("  [FIXTURE:{0}] id={1} source={2} created={3} preview={4}" -f $parts[1], $parts[0], $parts[2], $parts[4], $parts[3])
    }
}
Write-Host ("  Fixture memories: {0} | Preserved real/unclassified memories: {1}" -f $fixtureMemoryIds.Count, $preservedMemoryRows.Count)
foreach ($p in $preservedMemoryRows) {
    Write-Host "  [PRESERVED] $p"
}
Write-Host ""

# 2. Classify outbox_events (synthetic dead-letter/orphan events vs events linked to fixture memories)
$fixtureMemCsv = if ($fixtureMemoryIds.Count -gt 0) { ($fixtureMemoryIds | ForEach-Object { "'$_'" }) -join "," } else { "'00000000-0000-0000-0000-000000000000'" }
$outboxRows = Invoke-DevPsqlLines -PgUser $pgUser -PgPass $pgPass -DevDb $devDb -Sql @"
SELECT
    o.id::text,
    o.aggregate_id::text,
    o.status,
    o.event_type,
    COALESCE(o.last_error, '<none>'),
    CASE
        WHEN o.aggregate_id::text IN ($fixtureMemCsv) THEN 'linked_to_fixture_memory'
        WHEN m.id IS NULL AND (
            o.last_error IN (
                'max retries exhausted',
                'prior worker error',
                'processing lease expired on final attempt',
                'simulated retry test',
                'vector store failure: Qdrant collection check failed'
            )
            OR o.locked_by IN ('worker-a','worker-b','worker-c','worker-d','worker-crash','worker-it-1','it-qdrant-worker','it-qdrant-del-worker')
        ) THEN 'orphan_synthetic_test_event'
        WHEN m.id IS NULL AND o.event_type = 'memory.deleted' AND o.status IN ('pending', 'processed') AND o.payload ? 'memory_id'
            AND o.payload->>'source_id' IN (
                SELECT id::text FROM memory_sources WHERE title = 'Integration test source' AND external_ref = 'it-001'
            ) THEN 'deleted_fixture_outbox'
        ELSE 'preserved_outbox'
    END AS classification
FROM outbox_events o
LEFT JOIN memories m ON m.id = o.aggregate_id
ORDER BY o.created_at;
"@

$fixtureOutboxIds = [System.Collections.Generic.List[string]]::new()
$preservedOutboxCount = 0
Write-Host "[2/5] Outbox classification (outbox_events):"
foreach ($line in $outboxRows) {
    $parts = $line -split "\|", 6
    if ($parts[5] -eq "preserved_outbox") {
        $preservedOutboxCount++
    } else {
        $fixtureOutboxIds.Add($parts[0])
        Write-Host ("  [OUTBOX:{0}] id={1} mem={2} status={3} type={4} err={5}" -f $parts[5], $parts[0], $parts[1], $parts[2], $parts[3], $parts[4])
    }
}
Write-Host ("  Fixture outbox events: {0} | Preserved outbox events: {1}" -f $fixtureOutboxIds.Count, $preservedOutboxCount)
Write-Host ""

# 3. Classify ingestion_requests
$idemRows = Invoke-DevPsqlLines -PgUser $pgUser -PgPass $pgPass -DevDb $devDb -Sql @"
SELECT endpoint, idempotency_key, status
FROM ingestion_requests
WHERE idempotency_key ~ '^it-(atomic|conc|fence|rollback)-[0-9a-f-]+$'
ORDER BY created_at;
"@
$fixtureIdemKeys = [System.Collections.Generic.List[string]]::new()
foreach ($line in $idemRows) {
    $parts = $line -split "\|", 3
    $fixtureIdemKeys.Add(("{0}|{1}" -f $parts[0], $parts[1]))
}
Write-Host ("[3/5] Test idempotency requests matched: {0}" -f $fixtureIdemKeys.Count)

# 4. Classify memory_sources (only test provenance sources not tied to preserved memories)
$srcRows = Invoke-DevPsqlLines -PgUser $pgUser -PgPass $pgPass -DevDb $devDb -Sql @"
SELECT s.id::text, COALESCE(s.title, ''), COALESCE(s.external_ref, '')
FROM memory_sources s
WHERE (
    (s.title = 'Integration test source' AND s.external_ref = 'it-001' AND COALESCE(s.metadata->>'test', '') = 'true')
    OR (s.title = 'Rollback test' AND s.external_ref IS NULL)
)
AND NOT EXISTS (
    SELECT 1 FROM memories pm
    WHERE pm.source_id = s.id AND pm.id::text NOT IN ($fixtureMemCsv)
)
ORDER BY s.created_at;
"@
$fixtureSourceIds = [System.Collections.Generic.List[string]]::new()
foreach ($line in $srcRows) {
    $parts = $line -split "\|", 3
    $fixtureSourceIds.Add($parts[0])
}
Write-Host ("[4/5] Test memory_sources matched (excluding preserved memories): {0}" -f $fixtureSourceIds.Count)

# 5. Inspect Qdrant dev points and ephemeral test collections
$qdrantUrl = "http://127.0.0.1:${qdrantHttpPort}"
$qdrantCols = Invoke-RestMethod "${qdrantUrl}/collections"
$ephemeralCols = @($qdrantCols.result.collections | Where-Object { $_.name -like "pallavi_it_*" -or $_.name -like "pallavi_real_bge_*" } | ForEach-Object { $_.name })
$devPointIdsInQdrant = [System.Collections.Generic.List[string]]::new()
if ($fixtureMemoryIds.Count -gt 0) {
    $ptLookup = Invoke-RestMethod -Method Post -Uri "${qdrantUrl}/collections/${devCollection}/points" -ContentType "application/json" -Body (@{
        ids = @($fixtureMemoryIds)
        with_payload = $false
        with_vector = $false
    } | ConvertTo-Json)
    foreach ($pt in $ptLookup.result) {
        $devPointIdsInQdrant.Add([string]$pt.id)
    }
}
Write-Host ("[5/5] Qdrant fixture points in '{0}': {1} | Ephemeral Qdrant test collections: {2}" -f $devCollection, $devPointIdsInQdrant.Count, $ephemeralCols.Count)
foreach ($ec in $ephemeralCols) {
    Write-Host "  [EPHEMERAL COLLECTION] $ec"
}
Write-Host ""

if (-not $Execute) {
    Write-Host "[DRY-RUN COMPLETE] No PostgreSQL rows or Qdrant vectors/collections were modified."
    Write-Host "To execute verified cleanup of ONLY the classified fixture UUIDs above, run:"
    Write-Host "  .\scripts\cleanup-dev-fixtures.ps1 -Execute -ConfirmDatabase `"$devDb`""
    exit 0
}

if ($ConfirmDatabase -ne $devDb) {
    Write-Error "Confirmation mismatch: pass -ConfirmDatabase `"$devDb`" to authorize persistent dev cleanup."
}
$prompt = Read-Host "Type DELETE-TEST-FIXTURES to delete ONLY the listed fixture UUIDs from '$devDb' (real records stay untouched)"
if ($prompt -ne "DELETE-TEST-FIXTURES") {
    Write-Error "Cleanup aborted by operator."
}

$sqlStatements = [System.Collections.Generic.List[string]]::new()
$sqlStatements.Add("BEGIN;")
if ($IncludeOutboxHistory -and $fixtureOutboxIds.Count -gt 0) {
    $outboxCsv = ($fixtureOutboxIds | ForEach-Object { "'$_'::uuid" }) -join ","
    $sqlStatements.Add("DELETE FROM outbox_events WHERE id IN ($outboxCsv);")
}
if ($fixtureMemoryIds.Count -gt 0) {
    $sqlStatements.Add("DELETE FROM memories WHERE id IN ($(($fixtureMemoryIds | ForEach-Object { "'$_'::uuid" }) -join ","));")
}
if ($fixtureSourceIds.Count -gt 0) {
    $sqlStatements.Add("DELETE FROM memory_sources WHERE id IN ($(($fixtureSourceIds | ForEach-Object { "'$_'::uuid" }) -join ","));")
}
if ($fixtureIdemKeys.Count -gt 0) {
    foreach ($pair in $fixtureIdemKeys) {
        $ep, $ik = $pair -split "\|", 2
        $epEsc = $ep.Replace("'", "''")
        $ikEsc = $ik.Replace("'", "''")
        $sqlStatements.Add("DELETE FROM ingestion_requests WHERE endpoint = '$epEsc' AND idempotency_key = '$ikEsc';")
    }
}
$sqlStatements.Add("COMMIT;")
$txSql = $sqlStatements -join "`n"

docker compose exec -T -e PGPASSWORD=$pgPass postgres psql -U $PgUser -d $devDb -v ON_ERROR_STOP=1 -c $txSql
if ($LASTEXITCODE -ne 0) {
    Write-Error "Transactional PostgreSQL cleanup failed."
}

if ($devPointIdsInQdrant.Count -gt 0) {
    $null = Invoke-RestMethod -Method Post -Uri "${qdrantUrl}/collections/${devCollection}/points/delete?wait=true" -ContentType "application/json" -Body (@{
        points = @($devPointIdsInQdrant)
    } | ConvertTo-Json)
}
foreach ($ec in $ephemeralCols) {
    $null = Invoke-RestMethod -Method Delete -Uri "${qdrantUrl}/collections/${ec}"
}

Write-Host "[CLEANUP COMPLETE] Removed classified fixture IDs only; preserved all non-fixture records."
