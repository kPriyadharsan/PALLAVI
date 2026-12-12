# PALLAVI - One-Time Owner Identity Bootstrap (Windows PowerShell)
param(
    [string]$ExternalKey = "owner",
    [string]$DisplayName = "Local Owner",
    [string]$Label = "bootstrap-owner-token",
    [switch]$Json
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== PALLAVI M06 Owner Bootstrap ==="
Write-Host "Checking configuration and running one-time idempotent owner bootstrap via pallavi-cli..."
Write-Host "NOTE: Save any newly printed API token in a secure password manager; it is shown only once."
Write-Host ""

$cliArgs = @("bootstrap-owner", "--external-key", $ExternalKey, "--display-name", $DisplayName, "--label", $Label)
if ($Json) {
    $cliArgs += "--json"
}

cargo run -p pallavi-cli -- @cliArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
