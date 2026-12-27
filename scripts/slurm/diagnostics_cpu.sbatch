#!/bin/bash
#SBATCH --job-name=rift-diag
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=150G
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
# Task 0 diagnoses the finished pilots; tasks 1-5 train one network each and then diagnose it (research/DIAGNOSTIC_EXPERIMENTS.md).
# One job runs all six side by side, 21 cores each: the big_compute queues refuse to start jobs below 128 cores.
# Submit from the repository root, to one partition with one kind of processor (the cluster refuses lists):
#   sbatch -p <partition> -o $SCRATCH/rift/logs/%x-%j.out scripts/slurm/diagnostics_cpu.sbatch
# Finished runs are skipped.
set -euo pipefail
R=${SCRATCH:-/scratch/$USER}/rift
ENV=$(mktemp -d /dev/shm/rift.XXXXXX)  # PyTorch crashed when loaded from Lustre, so run it from memory
trap 'rm -r "$ENV"' EXIT
tar xf "$R/envs/cpu-env.tar" -C "$ENV"
PY=$ENV/env/python/bin/python3.12
export PYTHONPATH=src:$ENV/env/site PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 RIFT_FP32=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=21
date; hostname; lscpu | grep "Model name"
train() {  # train <folder> <module> <arguments>
  local out=$R/results/$1
  mkdir -p "$out"
  [ -f "$out/result.json" ] || $PY -m "rift.$2" --out "$out" "${@:3}"
  [ -f "$out/diagnosis.json" ] || $PY -m rift.diagnostics "$out"
}
H=horizon-fp32 T=transition
run() {
  case $1 in
    0) for r in rand-TS rand-US rand-T rel-TS rel-US; do d=$R/results/horizon/pilot-$r; [ -f "$d/diagnosis.json" ] || $PY -m rift.diagnostics "$d"; done ;;
    1) train $H/pilot-rel-TS horizon --arm TS --positions rel --seed 0 ;;
    2) train $H/pilot-rel-US horizon --arm US --positions rel --seed 0 ;;
    3) train $H/pilot-rand-U horizon --arm U --positions rand --seed 0 ;;
    4) train $T/state-s0 transition --carry state --seed 0 ;;
    5) train $T/hidden-s0 transition --carry hidden --seed 0 ;;
  esac
  date; echo TASK_DONE
}
mapfile -t CORES < <($PY -c 'import os; print(*sorted(os.sched_getaffinity(0)), sep="\n")')
pids=()
for i in 0 1 2 3 4 5; do
  mine=$(IFS=,; echo "${CORES[*]:i*21:21}")
  ( taskset -cp "$mine" $BASHPID; run $i ) >> "$R/logs/$SLURM_JOB_NAME-${SLURM_JOB_ID}_$i.out" 2>&1 &
  pids+=($!)
done
failed=0
for i in 0 1 2 3 4 5; do wait "${pids[$i]}" || { echo "task $i FAILED"; failed=1; }; done
date; echo "ALL_FINISHED failed=$failed"
exit $failed
