#!/bin/bash
# Longer programs. Restartable: finished runs are skipped. Usage: scripts/run_horizon.sh <python> pilot|confirm [rel|rand]
set -euo pipefail
PY=$1 STAGE=$2 OUT=experiments/results/horizon
export PYTHONPATH=src TRITON_DEFAULT_FP_FUSION=1
go() { mkdir -p "$OUT/$1"; [ -f "$OUT/$1/result.json" ] || $PY -m rift.horizon --out "$OUT/$1" "${@:2}" 2>&1 | tee "$OUT/$1/train.log"; }
if [ "$STAGE" = pilot ]; then
  for p in rel rand; do for a in TS US; do go pilot-$p-$a --arm $a --positions $p --seed 0; done; done
  best=$($PY scripts/summarise_horizon.py $OUT positions)
  for a in T U; do go pilot-$best-$a --arm $a --positions $best --seed 0; done
else
  for s in 1 2 3 4 5; do for a in TS US T U; do go main-$a-s$s --arm $a --positions "$3" --seed $s --split test; done; done
fi
$PY scripts/summarise_horizon.py $OUT "$STAGE"
echo HORIZON_DONE
