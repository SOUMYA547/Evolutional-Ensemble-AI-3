#!/usr/bin/env bash
# macOS / Linux: create venv + install dependencies.   Usage: bash scripts/setup.sh
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python main.py doctor
