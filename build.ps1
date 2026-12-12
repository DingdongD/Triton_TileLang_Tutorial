$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    py -3.12 -m venv .venv
}
& $Python -m pip install -r requirements.txt pyinstaller==6.16.0
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
& $Python -m PyInstaller --windowed --onefile --name KernelLab --icon lab.ico --noconfirm --add-data 'worker.py:.' --add-data 'lessons/*.py:lessons' --add-data 'GUIDE.md:.' --add-data 'style.qss:.' app.py
if ($LASTEXITCODE) { throw 'Packaging failed' }
Write-Output (Join-Path $PSScriptRoot 'dist\KernelLab.exe')
