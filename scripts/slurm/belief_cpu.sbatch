#!/bin/bash
#SBATCH --job-name=rift-belief
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --open-mode=append
# Three networks, three seeds, 14 cores each, side by side, plus the reference solvers on the last 2 cores
# (research/BELIEF_EXPERIMENT.md). The big_compute queues refuse to start jobs below 128 cores. Finished runs are skipped.
#   sbatch -p <partition> -o $SCRATCH/rift/logs/%x-%j.out scripts/slurm/belief_cpu.sbatch
# Short check: sbatch -p compute -c 16 --mem=30G -t 00:30:00 -o ... scripts/slurm/belief_cpu.sbatch check
set -euo pipefail
R=${SCRATCH:-/scratch/${USER:?}}/rift
ENV=$(mktemp -d /dev/shm/rift.XXXXXX)  # PyTorch crashed when loaded from Lustre, so run it from memory
trap 'rm -r "${ENV:?}"' EXIT
tar xf "$R/envs/cpu-env.tar" -C "$ENV"
PY=$ENV/env/python/bin/python3.12
export PYTHONPATH=src:$ENV/env/site PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
date; hostname; lscpu | grep "Model name"
if [ "${1:-}" = check ]; then
  export OMP_NUM_THREADS=14
  T=$R/results/belief-check-${SLURM_JOB_ID:?}
  for k in none memory commit; do
    time $PY -m rift.belief --keep $k --steps 100 --n 100 --draws 8 --out "$T"
    mv "$T/$k-s0/result.json" "$T/$k-first.json"  # without its result a run must pick up from the saved model
    $PY -m rift.belief --keep $k --steps 100 --n 100 --draws 8 --out "$T" > /dev/null
    cmp "$T/$k-first.json" "$T/$k-s0/result.json" && echo "RESUME_OK $k"
  done
  time $PY -m rift.belief --keep references --n 100 --draws 8 --out "$T"
  echo CHECK_OK; exit
fi
mapfile -t CORES < <($PY -c 'import os; print(*sorted(os.sched_getaffinity(0)), sep="\n")')
pids=() names=() at=0
go() {  # go <cores> <name> <arguments>
  local mine; mine=$(IFS=,; echo "${CORES[*]:at:$1}"); at=$((at + $1))
  ( export OMP_NUM_THREADS=$1; taskset -cp "$mine" $BASHPID; $PY -m rift.belief --out "$R/results/belief" "${@:3}"; date; echo TASK_DONE ) \
    >> "$R/logs/$SLURM_JOB_NAME-${SLURM_JOB_ID}_$2.out" 2>&1 &
  pids+=($!); names+=("$2")
}
for s in 0 1 2; do for k in none memory commit; do go 14 $k-s$s --keep $k --seed $s; done; done
go 2 references --keep references
failed=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "${names[$i]} FAILED"; failed=1; }; done
date; echo "ALL_FINISHED failed=$failed"
exit $failed
