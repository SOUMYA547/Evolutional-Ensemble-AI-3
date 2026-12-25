# Windows PowerShell: create venv + install dependencies.   Usage:  .\scripts\setup.ps1
$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv")) { python -m venv .venv }
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python main.py doctor
