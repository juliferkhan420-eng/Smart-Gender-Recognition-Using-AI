# One-time local setup for Smart Gender Recognition
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = "C:\Users\hp\AppData\Local\Programs\Python\Python311\python.exe"
if (-not (Test-Path $py)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $py = $cmd.Source }
}
if (-not $py -or -not (Test-Path $py)) { throw "Python 3.11 not found. Install Python first." }

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    & $py -m venv .venv
}

& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m ipykernel install --user --name=waqar-gender --display-name="Python (Gender AI)"

Write-Host ""
Write-Host "Setup done. Next:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  jupyter notebook Gender_Face_Classification.ipynb"
Write-Host "Or run smoke test:  .\.venv\Scripts\python.exe smoke_test.py"
