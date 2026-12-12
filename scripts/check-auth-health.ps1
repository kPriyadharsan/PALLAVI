# PALLAVI - Inspect Authentication Configuration & Bootstrap Readiness (Windows PowerShell)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== PALLAVI Auth Health Check ==="
cargo run -p pallavi-cli -- auth-status
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
