# Windows PowerShell: full pipeline.   Usage:  .\scripts\run_all.ps1 -Profile quick -NJobs 8
param([string]$Profile = "quick", [int]$NJobs = 4)
$ErrorActionPreference = "Stop"
& .\.venv\Scripts\Activate.ps1
python main.py all --profile $Profile --n-jobs $NJobs
python main.py advanced --profile $Profile --n-jobs $NJobs     # optional research extension
python main.py compare --profile $Profile
python main.py plots --profile $Profile
python main.py report --profile $Profile
