$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    py -3.12 -m venv .venv
}
& $Python -m pip install -r env/requirements.txt pyinstaller==6.16.0
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
& $Python -m PyInstaller --windowed --onefile --name KernelLab --icon desktop/lab.ico --noconfirm --add-data 'runtime/worker.py:runtime' --add-data 'lessons:lessons' --add-data 'library:library' --add-data 'GUIDE.md:.' --exclude-module PySide6 --exclude-module PyQt5 --add-data 'desktop/ui:desktop/ui' app.py
if ($LASTEXITCODE) { throw 'Packaging failed' }
Write-Output (Join-Path $Root 'dist\KernelLab.exe')
