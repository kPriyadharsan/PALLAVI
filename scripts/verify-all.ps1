# PALLAVI - Verification Script (Windows PowerShell)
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

Write-Host "[PALLAVI] All verification checks passed."
