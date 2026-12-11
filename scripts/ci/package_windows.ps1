# Package Calibr for Windows in two steps so executables can be signed between them.
#
#   -Step stage    copy calibr.exe, calibr-app.exe, LICENSE, README.md to staging\
#   -Step package  build the portable .zip and the NSIS installer from staging\
#
# Env: TARGET, VERSION, BASE_VERSION, TAG, ARTIFACT_SUFFIX, SIGN (true|false).
# Unsigned builds get "-unsigned" in their file names. The installer is written
# to dist\; sign it afterwards, then run verify_signatures.ps1.
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('stage', 'package')]
    [string]$Step
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $repoRoot

foreach ($name in 'TARGET', 'VERSION', 'BASE_VERSION', 'TAG', 'ARTIFACT_SUFFIX') {
    if ([string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($name))) {
        throw "$name is required"
    }
}

$staging = Join-Path $repoRoot 'staging'
$dist = Join-Path $repoRoot 'dist'
$unsignedSuffix = if ($env:SIGN -eq 'true') { '' } else { '-unsigned' }

function Get-Makensis {
    $cmd = Get-Command makensis -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $default = 'C:\Program Files (x86)\NSIS\makensis.exe'
    if (-not (Test-Path $default)) {
        choco install nsis -y --no-progress | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "choco install nsis failed ($LASTEXITCODE)" }
    }
    return $default
}

switch ($Step) {
    'stage' {
        $binDir = Join-Path $repoRoot "target\$env:TARGET\release"
        New-Item -ItemType Directory -Force -Path $staging | Out-Null
        Copy-Item (Join-Path $binDir 'calibr.exe'), (Join-Path $binDir 'calibr-app.exe'), LICENSE, README.md, `
            'crates\calibr-app\assets\fonts\ORLO-OFL.txt', 'crates\calibr-app\assets\fonts\JETBRAINSMONO-OFL.txt' -Destination $staging
        Write-Host "Staged executables in $staging"
    }
    'package' {
        New-Item -ItemType Directory -Force -Path $dist | Out-Null

        $zip = Join-Path $dist "calibr-$env:TAG-$env:ARTIFACT_SUFFIX$unsignedSuffix.zip"
        Compress-Archive -Path (Join-Path $staging '*') -DestinationPath $zip -Force

        $icon = Join-Path $repoRoot 'packaging\icons\calibr.ico'
        if (-not (Test-Path $icon)) { throw "$icon missing: generate it with scripts/ci/make_icons.sh ico" }

        # VIProductVersion must be numeric X.Y.Z.W.
        $viVersion = "$env:BASE_VERSION.0"
        $setup = Join-Path $dist "calibr-$env:VERSION-x86_64-setup$unsignedSuffix.exe"
        $makensis = Get-Makensis
        & $makensis "/DVERSION=$env:VERSION" "/DVI_VERSION=$viVersion" "/DBIN_DIR=$staging" `
            "/DREPO_ROOT=$repoRoot" "/DICON_FILE=$icon" "/DOUT_FILE=$setup" packaging\windows\calibr.nsi
        if ($LASTEXITCODE -ne 0) { throw "makensis failed ($LASTEXITCODE)" }

        "SETUP_EXE=$setup" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
        Get-ChildItem $dist | Format-Table Name, Length
    }
}
