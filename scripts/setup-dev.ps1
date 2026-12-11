# SALLAVI - Local Development Bootstrap Script (Windows PowerShell)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "[SALLAVI] Created .env from .env.example. Update POSTGRES_PASSWORD before production use."
} else {
    Write-Host "[SALLAVI] .env already exists."
}

if (-not (Test-Path ".venv")) {
    Write-Host "[SALLAVI] Creating Python virtual environment at .venv..."
    python -m venv .venv
}

Write-Host "[SALLAVI] Installing Python AI worker (dev extras) into .venv..."
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -e ".\apps\ai-worker[dev]"

Write-Host "[SALLAVI] Checking Docker availability..."
if (Get-Command docker -ErrorAction SilentlyContinue) {
    docker compose up -d
    docker compose ps
} else {
    Write-Warning "Docker CLI not found in PATH. Install Docker Desktop to start PostgreSQL and Qdrant containers."
}
