# PALLAVI - Local Development Bootstrap Script (Windows PowerShell)
param(
    [switch]$SkipPython
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function New-RandomHexToken {
    param([int]$ByteCount = 24)
    $bytes = New-Object byte[] $ByteCount
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $rng.GetBytes($bytes)
    } finally {
        $rng.Dispose()
    }
    return ([System.BitConverter]::ToString($bytes) -replace "-", "").ToLowerInvariant()
}

function Get-EnvValue {
    param(
        [string]$FilePath,
        [string]$Key
    )
    $pattern = "^\s*" + [regex]::Escape($Key) + "\s*=(.*)$"
    foreach ($line in Get-Content -Path $FilePath -Encoding UTF8) {
        if ($line -match $pattern) {
            return $Matches[1].Trim()
        }
    }
    return ""
}

function Set-EnvValueIfEmpty {
    param(
        [string]$FilePath,
        [string]$Key,
        [string]$NewValue
    )
    $lines = Get-Content -Path $FilePath -Encoding UTF8
    $pattern = "^\s*" + [regex]::Escape($Key) + "\s*=(.*)$"
    $updated = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match $pattern) {
            $current = $Matches[1].Trim()
            if ([string]::IsNullOrWhiteSpace($current) -or $current -like "change_me*") {
                $lines[$i] = "$Key=$NewValue"
                $updated = $true
            }
            break
        }
    }
    if ($updated) {
        Set-Content -Path $FilePath -Value $lines -Encoding UTF8
    }
    return $updated
}

Write-Host "=== PALLAVI Windows Local Setup ==="

# 1. Check whether Docker CLI is installed
Write-Host "[1/6] Checking Docker CLI..."
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Error "Docker CLI ('docker') is not installed or not in PATH. Install Docker Desktop for Windows (with WSL 2 backend) and reopen PowerShell."
}

# 2. Check whether Docker Desktop daemon is running
Write-Host "[2/6] Checking Docker Desktop daemon..."
$null = docker info --format "{{.ServerVersion}}" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker Desktop is not running or WSL 2 engine is not ready. Start Docker Desktop, wait until it shows 'Engine running', and rerun this script."
}

# 3. Check whether .env exists; create from .env.example ONLY when missing
Write-Host "[3/6] Checking .env configuration..."
if (-not (Test-Path ".env.example")) {
    Write-Error "Missing .env.example in repository root."
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    $generatedPgPass = Set-EnvValueIfEmpty -FilePath ".env" -Key "POSTGRES_PASSWORD" -NewValue (New-RandomHexToken -ByteCount 20)
    $generatedToken = Set-EnvValueIfEmpty -FilePath ".env" -Key "AI_WORKER_INTERNAL_TOKEN" -NewValue (New-RandomHexToken -ByteCount 24)
    Write-Host "[PALLAVI] Created .env from .env.example (existing files are never overwritten)."
    if ($generatedPgPass) {
        Write-Host "[PALLAVI] Generated a random local POSTGRES_PASSWORD in .env."
    }
    if ($generatedToken) {
        Write-Host "[PALLAVI] Generated a random local AI_WORKER_INTERNAL_TOKEN in .env."
    }
} else {
    Write-Host "[PALLAVI] Existing .env found (leaving it untouched)."
}

# Validate required credentials without printing any secret values
$pgPassword = Get-EnvValue -FilePath ".env" -Key "POSTGRES_PASSWORD"
if ([string]::IsNullOrWhiteSpace($pgPassword)) {
    Write-Error "POSTGRES_PASSWORD in .env is empty. Set a strong password in .env before starting PostgreSQL."
}

Write-Host "[PALLAVI] Configuration notes:"
Write-Host "  - Required: POSTGRES_PASSWORD, POSTGRES_USER, POSTGRES_DB (already set in .env)."
Write-Host "  - Optional: PALLAVI_EXTRACTION_PROVIDER/BASE_URL/API_KEY/MODEL (only needed for /api/v1/memories/ingest)."
Write-Host "  - Security: Rust API has no public client auth yet; keep API_HOST=127.0.0.1 locally."

# 4. Validate Docker Compose configuration
Write-Host "[4/6] Validating Docker Compose configuration..."
docker compose config --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker Compose configuration validation failed. Check .env and docker-compose.yml."
}

# 5. Start required services and wait for health checks
Write-Host "[5/6] Starting PostgreSQL and Qdrant containers..."
docker compose up -d --wait
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to start Docker services. Inspect logs with: docker compose logs"
}

Write-Host "[6/6] Docker service status:"
docker compose ps

if (-not $SkipPython) {
    if (Get-Command python -ErrorAction SilentlyContinue) {
        if (-not (Test-Path ".venv")) {
            Write-Host "[PALLAVI] Creating Python virtual environment at .venv..."
            python -m venv .venv
        }
        Write-Host "[PALLAVI] Installing Python AI worker (dev extras) into .venv..."
        & .\.venv\Scripts\python.exe -m pip install --upgrade pip
        & .\.venv\Scripts\python.exe -m pip install -e ".\apps\ai-worker[dev]"
    } else {
        Write-Warning "Python not found in PATH. Install Python 3.12+ to run apps/ai-worker."
    }
}

Write-Host "[PALLAVI] Local infrastructure is ready."
