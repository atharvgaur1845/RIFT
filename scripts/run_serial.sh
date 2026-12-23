#!/bin/bash
# Serial computation pilot. Restartable: finished runs are skipped. Usage: scripts/run_serial.sh <python> <dir with E1 results>
set -euo pipefail
PY=$1 OLD=$2 OUT=experiments/results/serial
export PYTHONPATH=src TRITON_DEFAULT_FP_FUSION=1
go() { mkdir -p "$OUT/$1"; [ -f "$OUT/$1/result.json" ] || $PY -m rift.serial --out "$OUT/$1" "${@:2}" 2>&1 | tee "$OUT/$1/train.log"; }
for s in 1 2 3; do go A1-s$s --arm A1 --seed $s --reuse "$OLD/main/E1-s$s"; done
go grid-256k-8k --arm A1 --seed 0 --reuse "$OLD/pilot/E1-n256k-lr1e-3"
go grid-1M-12k --arm A1 --seed 0 --reuse "$OLD/pilot/E1-n1M-lr1e-3"
for s in 1 2 3; do for a in R A2 A4 A3 A1d; do go $a-s$s --arm $a --seed $s; done; done
go grid-256k-12k --arm A1 --seed 0 --steps 12000
go grid-1M-8k --arm A1 --seed 0 --n 1048576
$PY scripts/summarise_serial.py $OUT
echo SERIAL_DONE
