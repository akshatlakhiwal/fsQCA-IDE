# Setup runtimes.ps1 - Download and set up portable Python in tools\python (no system install).
# Run from the fsQCA folder or from tools folder. Requires PowerShell 5+ and internet.
# Usage: Right-click -> Run with PowerShell, or: powershell -ExecutionPolicy Bypass -File "tools\Setup runtimes.ps1"

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = (Get-Item $ScriptDir).Parent.FullName
if ((Split-Path -Leaf $ScriptDir) -ne "tools") {
    $ProjectRoot = $ScriptDir
    $ScriptDir = Join-Path $ProjectRoot "tools"
}
$ToolsPython = Join-Path $ScriptDir "python"
$Requirements = Join-Path $ProjectRoot "requirements.txt"

$PyVersion = "3.11.9"
$PyZip = "python-$PyVersion-embed-amd64.zip"
$PyUrl = "https://www.python.org/ftp/python/$PyVersion/$PyZip"
$GetPipUrl = "https://bootstrap.pypa.io/get-pip.py"

Write-Host "fsQCA: Setting up portable Python in $ToolsPython" -ForegroundColor Cyan
if (Test-Path $ToolsPython) {
    Write-Host "  tools\python already exists. Delete it first to reinstall." -ForegroundColor Yellow
    exit 0
}

New-Item -ItemType Directory -Path $ToolsPython -Force | Out-Null
$zipPath = Join-Path $env:TEMP $PyZip

Write-Host "  Downloading Python $PyVersion embeddable package..." -ForegroundColor Gray
$maxRetries = 3
for ($i = 1; $i -le $maxRetries; $i++) {
    try {
        Invoke-WebRequest -Uri $PyUrl -OutFile $zipPath -UseBasicParsing -TimeoutSec 120
        break
    } catch {
        if ($i -eq $maxRetries) {
            Write-Host "  Download failed after $maxRetries attempts: $_" -ForegroundColor Red
            exit 1
        }
        Write-Host "  Retry $i of $maxRetries..." -ForegroundColor Yellow
        Start-Sleep -Seconds 3
    }
}

Write-Host "  Extracting..." -ForegroundColor Gray
Expand-Archive -Path $zipPath -DestinationPath $ToolsPython -Force
Remove-Item $zipPath -ErrorAction SilentlyContinue

# Enable site-packages: uncomment "import site" in python*._pth
$pthFiles = Get-ChildItem -Path $ToolsPython -Filter "python*._pth"
foreach ($f in $pthFiles) {
    $content = Get-Content $f.FullName -Raw
    $content = $content -replace "#import site", "import site"
    Set-Content -Path $f.FullName -Value $content -NoNewline
}

Write-Host "  Installing pip..." -ForegroundColor Gray
$getPipPath = Join-Path $env:TEMP "get-pip.py"
for ($i = 1; $i -le 3; $i++) {
    try {
        Invoke-WebRequest -Uri $GetPipUrl -OutFile $getPipPath -UseBasicParsing -TimeoutSec 60
        break
    } catch {
        if ($i -eq 3) { throw }
        Start-Sleep -Seconds 2
    }
}
& (Join-Path $ToolsPython "python.exe") $getPipPath
Remove-Item $getPipPath -ErrorAction SilentlyContinue

if (Test-Path $Requirements) {
    Write-Host "  Installing Python dependencies from requirements.txt..." -ForegroundColor Gray
    $pipArgs = @("-m", "pip", "install", "-r", $Requirements, "--retries", "5", "--timeout", "120")
    $pipResult = & (Join-Path $ToolsPython "python.exe") @pipArgs 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  First attempt failed, retrying..." -ForegroundColor Yellow
        & (Join-Path $ToolsPython "python.exe") @pipArgs 2>&1 | Out-Null
    }
}

Write-Host "  Done. Portable Python is in tools\python" -ForegroundColor Green
Write-Host "  Run 'Start fsQCA.bat' to use it." -ForegroundColor Gray
