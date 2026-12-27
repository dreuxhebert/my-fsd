# Reproduce the Windows jaywalk setup used by this project.
# Run from the my-fsd folder:
#   powershell -File setup\setup_windows.ps1
#   powershell -File setup\setup_windows.ps1 -Jaywalk C:\Users\dreux\jaywalk

param(
    [string]$Jaywalk = $(if ($env:JAYWALK) { $env:JAYWALK } else { "C:\Users\dreux\jaywalk" })
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$Patch = Join-Path $PSScriptRoot "windows.patch"

if (-not (Test-Path $Jaywalk)) {
    Write-Host "jaywalk is not at $Jaywalk. Clone it first:"
    Write-Host "  git clone https://github.com/nuwandavek/jaywalk $Jaywalk"
    exit 1
}

Push-Location $Jaywalk
try {
    git apply --check $Patch 2>$null
    if ($LASTEXITCODE -eq 0) {
        git apply $Patch
        Write-Host "applied setup\windows.patch"
    } else {
        Write-Host "patch did not apply cleanly; it may already be applied. Check jaywalk\engine.py for win32."
    }
} finally {
    Pop-Location
}

$Python = Join-Path $Jaywalk ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host "no $Python yet. Create the venv, then install packages:"
    Write-Host "  python -m venv .venv"
    Write-Host "  .venv\Scripts\python.exe -m pip install -e ."
    $Python = "python"
}

& $Python -m pip install torch torchvision opencv-python pygame numpy pillow pyyaml websockets
Set-Content -Path (Join-Path $Repo "jaywalk_home.txt") -Value $Jaywalk -Encoding utf8
Write-Host "wrote jaywalk_home.txt -> $Jaywalk"
Write-Host "put chrome-headless-shell.exe, dxil.dll and dxcompiler.dll in $Jaywalk\browser"
Write-Host "then run: $Python -m coach.record --hours 0.2"
