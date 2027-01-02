$ErrorActionPreference = "Stop"

Write-Host "`n=== PROJECT SENTINEL SECURITY CHECK ===" -ForegroundColor Cyan

Write-Host "`n[1/3] Running tests..." -ForegroundColor Yellow
python -m pytest -v
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`n[2/3] Running dependency audit..." -ForegroundColor Yellow
python -m pip_audit --local
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`n[3/3] Running Bandit..." -ForegroundColor Yellow
python -m bandit -r ai-engine -ll
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`nAll security checks passed." -ForegroundColor Green
