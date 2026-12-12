# PALLAVI - List Security Principals and Capabilities (Windows PowerShell)
param(
    [switch]$Json
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$cliArgs = @("list-principals")
if ($Json) {
    $cliArgs += "--json"
}

cargo run -p pallavi-cli -- @cliArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
