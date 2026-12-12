# PALLAVI - Create Restricted Agent Principal & Credential (Windows PowerShell)
param(
    [Parameter(Mandatory = $true)]
    [string]$AgentKey,
    [string]$DisplayName = "",
    [string]$Label = "agent-runtime-token",
    [string]$ApiUrl = "http://127.0.0.1:8080",
    [string]$OwnerPrincipalId = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($DisplayName)) {
    $DisplayName = "Agent ($AgentKey)"
}

$ownerToken = $env:PALLAVI_OWNER_TOKEN
if ([string]::IsNullOrWhiteSpace($ownerToken)) {
    $secure = Read-Host "Enter Owner Bearer API Token (input hidden)" -AsSecureString
    $ptr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        $ownerToken = [System.Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
    } finally {
        [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
    }
}

if ([string]::IsNullOrWhiteSpace($ownerToken)) {
    Write-Error "Owner bearer token is required (set `$env:PALLAVI_OWNER_TOKEN or enter interactively)."
}

$headers = @{
    "Authorization" = "Bearer $ownerToken"
    "Content-Type"  = "application/json"
}

$principalBody = @{
    external_key   = $AgentKey
    display_name   = $DisplayName
    principal_type = "agent"
    role_template  = "agent"
}
if (-not [string]::IsNullOrWhiteSpace($OwnerPrincipalId)) {
    $principalBody["owner_principal_id"] = $OwnerPrincipalId
}

Write-Host "Creating least-privilege agent principal '$AgentKey'..."
$createdPrincipal = Invoke-RestMethod -Method Post -Uri "$ApiUrl/api/v1/security/principals" -Headers $headers -Body ($principalBody | ConvertTo-Json)

$credBody = @{
    principal_id = $createdPrincipal.id
    label        = $Label
} | ConvertTo-Json

Write-Host "Minting API credential for principal $($createdPrincipal.id)..."
$issued = Invoke-RestMethod -Method Post -Uri "$ApiUrl/api/v1/security/credentials" -Headers $headers -Body $credBody

Write-Host ""
Write-Host "Agent Principal Created:"
Write-Host "  Principal ID : $($createdPrincipal.id)"
Write-Host "  External Key : $($createdPrincipal.external_key)"
Write-Host "  Capabilities : $($createdPrincipal.capabilities -join ', ')"
Write-Host "  Token Prefix : $($issued.credential.token_prefix)"
Write-Host ""
Write-Host "ONE-TIME AGENT API TOKEN (save securely now; never displayed again):"
Write-Host $issued.api_token
