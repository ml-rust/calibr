# Verify Authenticode signatures on Calibr Windows artifacts and smoke-test the installer.
#
# Usage: verify_signatures.ps1 -Installer dist\calibr-X-x86_64-setup.exe [-Zip dist\calibr-vX-windows-x86_64.zip] [-Files a.exe, b.exe]
#
# Checks every executable (installer, -Files, and the .exe files inside -Zip):
# Get-AuthenticodeSignature is Valid with a timestamp, and `signtool verify /pa`
# passes. Then installs silently (/S, per-user), checks the installed files are
# signed and `calibr --version` runs, and uninstalls silently.
param(
    [Parameter(Mandatory = $true)]
    [string]$Installer,
    [string]$Zip,
    [string[]]$Files = @()
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

. (Join-Path $PSScriptRoot 'windows_signtool.ps1')
$signtool = Get-Signtool

function Assert-Signed([string]$file) {
    $sig = Get-AuthenticodeSignature -FilePath $file
    if ($sig.Status -ne 'Valid') {
        throw "$file : Authenticode status $($sig.Status) ($($sig.StatusMessage))"
    }
    if (-not $sig.TimeStamperCertificate) {
        throw "$file : signature has no timestamp"
    }
    & $signtool verify /pa /v $file | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$file : signtool verify /pa failed ($LASTEXITCODE)" }
    Write-Host "OK $file ($($sig.SignerCertificate.Subject))"
}

$work = Join-Path ([IO.Path]::GetTempPath()) ("calibr-verify-{0}" -f [guid]::NewGuid())
New-Item -ItemType Directory -Force -Path $work | Out-Null
try {
    $targets = @($Installer) + $Files
    if ($Zip) {
        Expand-Archive -Path $Zip -DestinationPath (Join-Path $work 'zip')
        $targets += Get-ChildItem (Join-Path $work 'zip') -Filter *.exe -Recurse | ForEach-Object FullName
    }
    foreach ($file in $targets) { Assert-Signed $file }

    # Silent per-user install smoke test.
    $installDir = Join-Path $work 'install'
    $proc = Start-Process -FilePath $Installer -ArgumentList '/S', "/D=$installDir" -Wait -PassThru
    if ($proc.ExitCode -ne 0) { throw "installer exited with $($proc.ExitCode)" }

    foreach ($exe in 'calibr.exe', 'calibr-app.exe') {
        $installed = Join-Path $installDir $exe
        if (-not (Test-Path $installed)) { throw "installer did not create $installed" }
        Assert-Signed $installed
    }
    $versionOutput = & (Join-Path $installDir 'calibr.exe') --version
    if ($LASTEXITCODE -ne 0) { throw "calibr --version failed ($LASTEXITCODE)" }
    Write-Host $versionOutput

    $uninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Calibr'
    if (-not (Test-Path $uninstallKey)) { throw 'installer did not register an uninstall entry' }

    # _?= keeps the uninstaller in place and makes it run synchronously.
    $uninstaller = Join-Path $installDir 'Uninstall.exe'
    $proc = Start-Process -FilePath $uninstaller -ArgumentList '/S', "_?=$installDir" -Wait -PassThru
    if ($proc.ExitCode -ne 0) { throw "uninstaller exited with $($proc.ExitCode)" }
    if (Test-Path (Join-Path $installDir 'calibr-app.exe')) { throw 'uninstall left calibr-app.exe behind' }
    if (Test-Path $uninstallKey) { throw 'uninstall left the uninstall registry entry behind' }

    Write-Host 'All Windows signature and installer checks passed.'
}
finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
