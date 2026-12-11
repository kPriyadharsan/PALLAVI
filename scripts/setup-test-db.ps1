# PALLAVI - Dedicated Integration Test PostgreSQL Database Setup (Windows PowerShell)
param(
    [switch]$UpdateUrl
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

function Set-OrInsertDotEnvValue {
    param(
        [string]$FilePath,
        [string]$Key,
        [string]$Value,
        [bool]$OverwriteExisting = $false
    )
    $lines = [System.Collections.Generic.List[string]]::new()
    foreach ($line in Get-Content -Path $FilePath -Encoding UTF8) {
        $lines.Add($line)
    }

    $activePattern = "^\s*" + [regex]::Escape($Key) + "\s*=(.*)$"
    $commentPattern = "^\s*#\s*" + [regex]::Escape($Key) + "\s*="

    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match $activePattern) {
            $current = $Matches[1].Trim()
            if ([string]::IsNullOrWhiteSpace($current) -or $OverwriteExisting) {
                $lines[$i] = "$Key=$Value"
                [System.IO.File]::WriteAllLines((Resolve-Path $FilePath), $lines, (New-Object System.Text.UTF8Encoding($false)))
                return "updated"
            }
            return "preserved"
        }
    }

    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match $commentPattern) {
            $lines.Insert($i + 1, "$Key=$Value")
            [System.IO.File]::WriteAllLines((Resolve-Path $FilePath), $lines, (New-Object System.Text.UTF8Encoding($false)))
            return "inserted"
        }
    }

    $lines.Add("$Key=$Value")
    [System.IO.File]::WriteAllLines((Resolve-Path $FilePath), $lines, (New-Object System.Text.UTF8Encoding($false)))
    return "appended"
}

Write-Host "=== PALLAVI Dedicated Test Database Setup ==="

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Error "Docker CLI ('docker') not found. Install Docker Desktop for Windows and reopen PowerShell."
}
$null = docker info --format "{{.ServerVersion}}" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker Desktop daemon is not running. Start Docker Desktop first."
}
if (-not (Test-Path ".env")) {
    Write-Error "Missing .env in repository root. Run .\scripts\setup-dev.ps1 first."
}

$pgUser = Get-DotEnvValue -FilePath ".env" -Key "POSTGRES_USER" -Default "pallavi"
$pgPass = Get-DotEnvValue -FilePath ".env" -Key "POSTGRES_PASSWORD" -Default ""
$pgHost = Get-DotEnvValue -FilePath ".env" -Key "POSTGRES_HOST" -Default "127.0.0.1"
$pgPort = Get-DotEnvValue -FilePath ".env" -Key "POSTGRES_PORT" -Default "5432"
$devDb = Get-DotEnvValue -FilePath ".env" -Key "POSTGRES_DB" -Default "pallavi_memory"
$testDb = Get-DotEnvValue -FilePath ".env" -Key "PALLAVI_TEST_DATABASE_DB" -Default "pallavi_memory_test"

if ([string]::IsNullOrWhiteSpace($pgPass)) {
    Write-Error "POSTGRES_PASSWORD in .env is blank. Configure .env before creating the test database."
}

$forbidden = @("pallavi_memory", "sallavi_memory", "postgres", "template0", "template1", $devDb.ToLowerInvariant())
$testDbLower = $testDb.ToLowerInvariant()
if ($forbidden -contains $testDbLower -or -not $testDbLower.Contains("test")) {
    Write-Error "Refusing unsafe test database name '$testDb'. Must differ from dev database ('$devDb') and include 'test'."
}
if ($testDb -notmatch "^[A-Za-z_][A-Za-z0-9_]*$") {
    Write-Error "Invalid PostgreSQL identifier '$testDb'. Use only letters, digits, and underscores."
}

Write-Host "[1/4] Ensuring PostgreSQL container is running and healthy (dev database '$devDb' stays untouched)..."
docker compose up -d postgres --wait
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed starting PostgreSQL container via docker compose."
}

Write-Host "[2/4] Checking whether test database '$testDb' exists..."
$exists = docker compose exec -T -e PGPASSWORD=$pgPass postgres psql -U $pgUser -d $devDb -tAc "SELECT 1 FROM pg_database WHERE datname = '$testDb';"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed querying PostgreSQL cluster metadata."
}
if (($exists | Out-String).Trim() -ne "1") {
    Write-Host "[2/4] Creating dedicated test database '$testDb' owned by '$pgUser'..."
    $escapedUser = $pgUser.Replace('"', '""')
    $escapedTestDb = $testDb.Replace('"', '""')
    docker compose exec -T -e PGPASSWORD=$pgPass postgres psql -U $pgUser -d $devDb -c "CREATE DATABASE `"$escapedTestDb`" OWNER `"$escapedUser`";"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed creating test database '$testDb'."
    }
} else {
    Write-Host "[2/4] Dedicated test database '$testDb' already exists (preserving schema and migration history)."
}

Write-Host "[3/4] Verifying connection to '$testDb'..."
$actualDb = docker compose exec -T -e PGPASSWORD=$pgPass postgres psql -U $pgUser -d $testDb -tAc "SELECT current_database();"
if ($LASTEXITCODE -ne 0 -or ($actualDb | Out-String).Trim() -ne $testDb) {
    Write-Error "Could not verify connection to dedicated test database '$testDb'."
}

Write-Host "[4/4] Configuring PALLAVI_TEST_DATABASE_URL in .env without printing secrets..."
$encodedUser = [System.Uri]::EscapeDataString($pgUser)
$encodedPass = [System.Uri]::EscapeDataString($pgPass)
$testUrl = "postgres://${encodedUser}:${encodedPass}@${pgHost}:${pgPort}/${testDb}"
$urlAction = Set-OrInsertDotEnvValue -FilePath ".env" -Key "PALLAVI_TEST_DATABASE_URL" -Value $testUrl -OverwriteExisting:$UpdateUrl.IsPresent
Write-Host "[PALLAVI] PALLAVI_TEST_DATABASE_URL $urlAction in .env (target DB: $testDb; credentials redacted)."
Write-Host "[PALLAVI] SQLx migrations apply automatically to '$testDb' when running ignored Rust integration tests:"
Write-Host "  cargo test -p pallavi-infrastructure --test postgres_ingestion -- --ignored"
Write-Host "  cargo test -p pallavi-infrastructure --test qdrant_semantic -- --ignored"
