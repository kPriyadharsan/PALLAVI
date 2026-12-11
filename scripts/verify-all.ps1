# SALLAVI - Verification Script (Windows PowerShell)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "[1/4] Checking Rust formatting..."
cargo fmt --all -- --check

Write-Host "[2/4] Running Clippy across workspace..."
cargo clippy --workspace --all-targets -- -D warnings

Write-Host "[3/4] Running Rust workspace tests..."
cargo test --workspace

Write-Host "[4/4] Running Python tests..."
$pythonExe = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
& $pythonExe -m pytest

Write-Host "[SALLAVI] All verification checks passed."
