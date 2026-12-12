# PALLAVI - Verification Script (Windows PowerShell)
param(
    [switch]$IncludeIntegrationTests,
    [switch]$IncludeRealModelTest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "[1/5] Checking Rust formatting..."
cargo fmt --all -- --check

Write-Host "[2/5] Running Clippy across workspace..."
cargo clippy --workspace --all-targets -- -D warnings

Write-Host "[3/5] Running Rust workspace tests..."
cargo test --workspace

Write-Host "[4/5] Running Python lint..."
$pythonExe = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
& $pythonExe -m ruff check apps/ai-worker tests

Write-Host "[5/5] Running Python tests..."
& $pythonExe -m pytest -v

if ($IncludeIntegrationTests) {
    Write-Host "[6/6] Running isolated PostgreSQL & Qdrant integration tests (requires PALLAVI_TEST_DATABASE_URL)..."
    cargo test -p pallavi-infrastructure --test postgres_ingestion -- --ignored
    cargo test -p pallavi-infrastructure --test qdrant_semantic -- --ignored
    cargo test -p pallavi-infrastructure --test security_harness -- --ignored
    cargo test -p pallavi-infrastructure --test agent_runtime -- --ignored
    if ($IncludeRealModelTest) {
        cargo test -p pallavi-infrastructure --test real_bge_m3 -- --ignored
    }
}

Write-Host "[PALLAVI] All verification checks passed."
