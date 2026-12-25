#!/usr/bin/env bash
# macOS / Linux: full pipeline.   Usage: bash scripts/run_all.sh quick 4
set -euo pipefail
PROFILE="${1:-quick}"; NJOBS="${2:-4}"
source .venv/bin/activate
python main.py all --profile "$PROFILE" --n-jobs "$NJOBS"
python main.py advanced --profile "$PROFILE" --n-jobs "$NJOBS"
python main.py compare --profile "$PROFILE"
python main.py plots --profile "$PROFILE"
python main.py report --profile "$PROFILE"
