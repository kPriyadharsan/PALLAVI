# PALLAVI - Start Local Development Services (Windows PowerShell)
param(
    [switch]$SkipInfra,
    [switch]$SkipWorker,
    [switch]$SkipApi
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

function Test-PortListening {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    return $null -ne $conn
}

function Wait-HttpHealthy {
    param(
        [string]$Url,
        [int]$TimeoutSecs = 45
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSecs)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri $Url -TimeoutSec 2 -UseBasicParsing
            if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 300) {
                return $true
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    return $false
}

Write-Host "=== PALLAVI Local Service Launcher ==="

if (-not (Test-Path ".env")) {
    Write-Error ".env is missing. Run .\scripts\setup-dev.ps1 first to create .env without overwriting existing config."
}

$apiHost = Get-DotEnvValue -FilePath ".env" -Key "API_HOST" -Default "127.0.0.1"
$apiPort = [int](Get-DotEnvValue -FilePath ".env" -Key "API_PORT" -Default "8080")
$workerHost = Get-DotEnvValue -FilePath ".env" -Key "AI_WORKER_HOST" -Default "127.0.0.1"
$workerPort = [int](Get-DotEnvValue -FilePath ".env" -Key "AI_WORKER_PORT" -Default "8090")

$logDir = Join-Path (Get-Location) "logs"
if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Path $logDir | Out-Null
}

# 1. Start PostgreSQL and Qdrant via Docker Compose (never touches volumes)
if (-not $SkipInfra) {
    Write-Host "[1/3] Ensuring PostgreSQL and Qdrant containers are healthy..."
    docker compose config --quiet
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Docker Compose validation failed."
    }
    docker compose up -d --wait
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to start Docker services. Inspect logs with: docker compose logs"
    }
}

# 2. Start Python AI Worker on loopback without creating duplicates
if (-not $SkipWorker) {
    if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
        Write-Error "Python virtual environment not found at .\.venv. Run .\scripts\setup-dev.ps1 first."
    }
    if (Test-PortListening -Port $workerPort) {
        Write-Host "[2/3] Python AI Worker is already listening on ${workerHost}:${workerPort} (skipping duplicate launch)."
    } else {
        Write-Host "[2/3] Starting Python AI Worker on ${workerHost}:${workerPort}..."
        $workerOut = Join-Path $logDir "ai-worker.stdout.log"
        $workerErr = Join-Path $logDir "ai-worker.stderr.log"
        $workerProc = Start-Process -FilePath ".\.venv\Scripts\python.exe" `
            -ArgumentList "-m", "uvicorn", "pallavi_ai_worker.main:app", "--app-dir", "apps/ai-worker/src", "--host", $workerHost, "--port", "$workerPort" `
            -WorkingDirectory (Get-Location) `
            -RedirectStandardOutput $workerOut `
            -RedirectStandardError $workerErr `
            -WindowStyle Hidden `
            -PassThru

        if (-not (Wait-HttpHealthy -Url "http://${workerHost}:${workerPort}/api/v1/health/ready" -TimeoutSecs 20)) {
            if (Test-Path $workerErr) {
                Get-Content $workerErr -Tail 30 | Write-Host
            }
            Write-Error "Python AI Worker (PID $($workerProc.Id)) failed readiness check on port $workerPort."
        }
        Write-Host "[2/3] Python AI Worker ready (PID $($workerProc.Id))."
    }
}

# 3. Start Rust Core API on loopback without creating duplicates
if (-not $SkipApi) {
    if (Test-PortListening -Port $apiPort) {
        Write-Host "[3/3] Rust Core API is already listening on ${apiHost}:${apiPort} (skipping duplicate launch)."
    } else {
        Write-Host "[3/3] Starting Rust Core API on ${apiHost}:${apiPort}..."
        $apiOut = Join-Path $logDir "api.stdout.log"
        $apiErr = Join-Path $logDir "api.stderr.log"
        $apiProc = Start-Process -FilePath "cargo" `
            -ArgumentList "run", "-p", "pallavi-api" `
            -WorkingDirectory (Get-Location) `
            -RedirectStandardOutput $apiOut `
            -RedirectStandardError $apiErr `
            -WindowStyle Hidden `
            -PassThru

        if (-not (Wait-HttpHealthy -Url "http://${apiHost}:${apiPort}/api/v1/health/ready" -TimeoutSecs 90)) {
            if (Test-Path $apiErr) {
                Get-Content $apiErr -Tail 40 | Write-Host
            }
            Write-Error "Rust Core API (PID $($apiProc.Id)) failed readiness check on port $apiPort."
        }
        Write-Host "[3/3] Rust Core API ready (PID $($apiProc.Id))."
    }
}

Write-Host ""
Write-Host "=== Running Service Status ==="
docker compose ps
Get-NetTCPConnection -LocalPort 5432,6333,6334,$workerPort,$apiPort -State Listen -ErrorAction SilentlyContinue |
    Select-Object LocalAddress,LocalPort,OwningProcess |
    Sort-Object LocalPort |
    Format-Table -AutoSize
Write-Host "Rust API:         http://${apiHost}:${apiPort}/api/v1/health/ready"
Write-Host "Ingestion Health: http://${apiHost}:${apiPort}/api/v1/ingestion/health"
Write-Host "AI Worker Ready:  http://${workerHost}:${workerPort}/api/v1/health/ready"
