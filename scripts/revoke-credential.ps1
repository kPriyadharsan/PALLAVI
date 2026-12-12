# PALLAVI - Revoke API Credential (Windows PowerShell)
param(
    [Parameter(Mandatory = $true)]
    [string]$CredentialId,
    [string]$Reason = "revoked by operator",
    [string]$ApprovalId = "",
    [string]$ApiUrl = "http://127.0.0.1:8080"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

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

$headers = @{
    "Authorization" = "Bearer $ownerToken"
    "Content-Type"  = "application/json"
}
if (-not [string]::IsNullOrWhiteSpace($ApprovalId)) {
    $headers["X-Approval-Id"] = $ApprovalId
}

$body = @{ reason = $Reason } | ConvertTo-Json
$res = Invoke-RestMethod -Method Post -Uri "$ApiUrl/api/v1/security/credentials/$CredentialId/revoke" -Headers $headers -Body $body
Write-Host "Credential $($res.id) (prefix=$($res.token_prefix)) status is now: $($res.status)"
