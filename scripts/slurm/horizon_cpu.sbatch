#!/bin/bash
#SBATCH --job-name=rift-horizon
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=3-00:00:00
#SBATCH --open-mode=append
# Pilot, then the confirmatory runs if research/LONG_HORIZON.md calls for them. Submit from the repository root:
#   sbatch -p <partition> -o $SCRATCH/rift/logs/%x-%j.out scripts/slurm/horizon_cpu.sbatch
# Restartable: finished runs are skipped.
set -euo pipefail
R=${SCRATCH:-/scratch/$USER}/rift
OUT=$R/results/horizon
PY=$R/envs/llm/bin/python
SUM="$PY scripts/summarise_horizon.py $OUT"
export PYTHONPATH=src PYTHONUNBUFFERED=1 OMP_PROC_BIND=close OMP_PLACES=cores CUDA_VISIBLE_DEVICES=
mkdir -p "$OUT"
date; lscpu | grep "Model name"
# Imports read thousands of small files; fetch them in parallel first.
find "$R/envs" -type f \( -name '*.py' -o -name '*.pyc' -o -name '*.so*' \) -print0 | xargs -0 -P 32 -n 64 cat > /dev/null
date
if [ ! -f "$OUT/fp32" ]; then  # pick the faster precision once and keep it for every run
  OMP_NUM_THREADS=16 srun --exact -n1 -c16 --mem=12G $PY scripts/bench_horizon.py | tee "$OUT/bench.txt"
  awk '/^FP32/{print $2}' "$OUT/bench.txt" > "$OUT/fp32"
fi
export RIFT_FP32=$(cat "$OUT/fp32")
[ -n "$RIFT_FP32" ]
pids=()
go() {  # go <cores> <name> <arguments>
  mkdir -p "$OUT/$2"
  [ -f "$OUT/$2/result.json" ] && return 0
  OMP_NUM_THREADS=$1 srun --exact -n1 -c"$1" --mem=12G $PY -m rift.horizon --out "$OUT/$2" "${@:3}" > "$OUT/$2/train.log" 2>&1 &
  pids+=($!)
}
finish() { local bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done; pids=(); date; [ $bad = 0 ] || { echo RUN_FAILED; exit 1; }; }

for p in rel rand; do for a in TS US; do go 32 pilot-$p-$a --arm $a --positions $p --seed 0; done; done
finish
best=$($SUM positions)
for a in T U; do go 32 pilot-$best-$a --arm $a --positions "$best" --seed 0; done
finish
if [ "$($SUM need_lr)" = yes ]; then
  for a in TS US T U; do go 32 pilot-$best-$a-lr3e-4 --arm $a --positions "$best" --seed 0 --lr 3e-4; done
  finish
fi
$SUM pilot; $SUM settings
echo PILOT_DONE
field() { $PY -c "import json,sys; d=json.load(open('$OUT/settings.json')); print(d['lr'][sys.argv[2]] if sys.argv[1]=='lr' else d[sys.argv[1]])" "$@"; }
if [ "$(field confirm)" = True ]; then
  for s in 1 2 3 4 5; do for a in US U TS T; do go 16 main-$a-s$s --arm $a --positions "$best" --seed $s --lr "$(field lr $a)" --split test; done; done
  finish
  $SUM confirm
fi
echo HORIZON_DONE
