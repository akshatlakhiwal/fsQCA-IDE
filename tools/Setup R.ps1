# Setup R.ps1 - Ensure R is available in tools\R (copy from existing install or download and install).
# Run from fsQCA folder or tools folder. Requires PowerShell 5+ and internet for download.
# Usage: powershell -ExecutionPolicy Bypass -File "tools\Setup R.ps1"

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = (Get-Item $ScriptDir).Parent.FullName
if ((Split-Path -Leaf $ScriptDir) -ne "tools") {
    $ProjectRoot = $ScriptDir
    $ScriptDir = Join-Path $ProjectRoot "tools"
}
$ToolsR = Join-Path $ScriptDir "R"
$RscriptExe = Join-Path $ToolsR "bin\Rscript.exe"

if (Test-Path $RscriptExe) {
    Write-Host "R is already in tools\R." -ForegroundColor Green
    exit 0
}

# Try to copy from Program Files or Program Files (x86)
$pf = ${env:ProgramFiles}
$pf86 = ${env:ProgramFiles} + " (x86)"
foreach ($base in $pf, $pf86) {
    $rBase = Join-Path $base "R"
    if (-not (Test-Path $rBase)) { continue }
    $rDirs = Get-ChildItem -Path $rBase -Directory -Filter "R-*" -ErrorAction SilentlyContinue | Sort-Object Name -Descending
    if ($rDirs) {
        $src = $rDirs[0].FullName
        Write-Host "Copying R from $src to tools\R ..." -ForegroundColor Cyan
        New-Item -ItemType Directory -Path $ToolsR -Force | Out-Null
        Copy-Item -Path "$src\*" -Destination $ToolsR -Recurse -Force
        if (Test-Path $RscriptExe) {
            Write-Host "R is ready in tools\R." -ForegroundColor Green
            exit 0
        }
    }
}

# Try current user's R (e.g. R 4.2+ installed with /CURRENTUSER)
$localProgs = Join-Path $env:LOCALAPPDATA "Programs"
$rBaseUser = Join-Path $localProgs "R"
if (Test-Path $rBaseUser) {
    $rDirs = Get-ChildItem -Path $rBaseUser -Directory -Filter "R-*" -ErrorAction SilentlyContinue | Sort-Object Name -Descending
    if ($rDirs) {
        $src = $rDirs[0].FullName
        Write-Host "Copying R from $src to tools\R ..." -ForegroundColor Cyan
        New-Item -ItemType Directory -Path $ToolsR -Force | Out-Null
        Copy-Item -Path "$src\*" -Destination $ToolsR -Recurse -Force
        if (Test-Path $RscriptExe) {
            Write-Host "R is ready in tools\R." -ForegroundColor Green
            exit 0
        }
    }
}

# Download and install R to tools\R
$RVersion = "4.4.2"
$RExe = "R-$RVersion-win.exe"
$RUrl = "https://cran.r-project.org/bin/windows/base/$RExe"
$TargetDir = $ToolsR
New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
$installerPath = Join-Path $env:TEMP $RExe

Write-Host "Downloading R $RVersion from CRAN (this may take a few minutes)..." -ForegroundColor Cyan
$maxRetries = 3
for ($i = 1; $i -le $maxRetries; $i++) {
    try {
        Invoke-WebRequest -Uri $RUrl -OutFile $installerPath -UseBasicParsing -TimeoutSec 300
        break
    } catch {
        if ($i -eq $maxRetries) {
            Write-Host "Download failed after $maxRetries attempts: $_" -ForegroundColor Red
            exit 1
        }
        Write-Host "Retry $i of $maxRetries..." -ForegroundColor Yellow
        Start-Sleep -Seconds 5
    }
}

Write-Host "Installing R into tools\R ..." -ForegroundColor Cyan
$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $installerPath
$psi.Arguments = "/VERYSILENT /DIR=`"$TargetDir`""
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true
$p = [System.Diagnostics.Process]::Start($psi)
$p.WaitForExit(300000)
Remove-Item $installerPath -ErrorAction SilentlyContinue

if (Test-Path $RscriptExe) {
    Write-Host "R is ready in tools\R." -ForegroundColor Green
    exit 0
}

# Installer may have created tools\R\R-4.x.x\ - move contents up
$versioned = Get-ChildItem -Path $TargetDir -Directory -Filter "R-*" -ErrorAction SilentlyContinue
if ($versioned) {
    $inner = $versioned[0].FullName
    Write-Host "Moving R files from versioned folder..." -ForegroundColor Gray
    Get-ChildItem -Path $inner -Force | Move-Item -Destination $TargetDir -Force
    Remove-Item $inner -Recurse -Force -ErrorAction SilentlyContinue
}

if (Test-Path $RscriptExe) {
    Write-Host "R is ready in tools\R." -ForegroundColor Green
    exit 0
}

Write-Host "R installation did not produce tools\R\bin\Rscript.exe. You may need to install R from https://cran.r-project.org/ and run 'Copy R to tools.bat'." -ForegroundColor Red
exit 1
