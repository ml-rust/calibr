# Authenticode-sign files with a PFX certificate (SHA-256 digest, RFC 3161 timestamp).
#
# Usage: sign_windows_pfx.ps1 -Path file1.exe, file2.exe
# Env:   WINDOWS_CERT_PFX_B64, WINDOWS_CERT_PASSWORD
# The PFX is written to RUNNER_TEMP and always deleted afterwards.
param(
    [Parameter(Mandatory = $true)]
    [string[]]$Path
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

if ([string]::IsNullOrWhiteSpace($env:WINDOWS_CERT_PFX_B64)) { throw 'WINDOWS_CERT_PFX_B64 is required' }
if ([string]::IsNullOrWhiteSpace($env:WINDOWS_CERT_PASSWORD)) { throw 'WINDOWS_CERT_PASSWORD is required' }

. (Join-Path $PSScriptRoot 'windows_signtool.ps1')
$signtool = Get-Signtool

$tempRoot = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { [IO.Path]::GetTempPath() }
$pfxPath = Join-Path $tempRoot ("calibr-signing-{0}.pfx" -f [guid]::NewGuid())
try {
    [IO.File]::WriteAllBytes($pfxPath, [Convert]::FromBase64String($env:WINDOWS_CERT_PFX_B64))
    foreach ($file in $Path) {
        & $signtool sign /f $pfxPath /p $env:WINDOWS_CERT_PASSWORD /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 $file
        if ($LASTEXITCODE -ne 0) { throw "signtool sign failed for $file ($LASTEXITCODE)" }
        Write-Host "Signed $file"
    }
}
finally {
    if (Test-Path $pfxPath) { Remove-Item -Force $pfxPath }
}
