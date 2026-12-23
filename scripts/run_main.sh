#!/usr/bin/env bash
# Extended tuning, selection, 30 confirmatory runs, analysis. Safe to restart.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY scripts/run_jobs.py experiments/configs/tune2.json
if [ ! -f experiments/configs/main.json ]; then
  $PY scripts/select_and_configure.py
  git add -A && git commit -q -m "Freeze confirmatory config from validation"
fi
$PY scripts/run_jobs.py experiments/configs/main.json
B=$($PY -c "import json;print(json.load(open('experiments/configs/main.json'))['baseline'])")
$PY -m rift.analysis experiments/results/main --baseline "$B" --out experiments/results/main/report.json
