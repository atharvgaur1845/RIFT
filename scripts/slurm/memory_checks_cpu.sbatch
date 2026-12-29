#!/bin/bash
#SBATCH --job-name=rift-memory
#SBATCH --cpus-per-task=16
#SBATCH --mem=30G
#SBATCH --time=24:00:00
#SBATCH --open-mode=append
# Why `memory` falls short at 32 statements (research/BELIEF_EXPERIMENT.md). Finished runs are skipped.
#   Check 1: sbatch -p compute -t 00:20:00 -o $SCRATCH/rift/logs/%x-error-%j.out scripts/slurm/memory_checks_cpu.sbatch error
#   Check 2: sbatch -p compute --array=0-2 -o $SCRATCH/rift/logs/%x-long-%A_s%a.out scripts/slurm/memory_checks_cpu.sbatch long
set -euo pipefail
R=${SCRATCH:-/scratch/${USER:?}}/rift
ENV=$(mktemp -d /dev/shm/rift.XXXXXX)  # PyTorch crashed when loaded from Lustre, so run it from memory
trap 'rm -r "${ENV:?}"' EXIT
tar xf "$R/envs/cpu-env.tar" -C "$ENV"
PY=$ENV/env/python/bin/python3.12
export PYTHONPATH=src:$ENV/env/site PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=14
date; hostname; lscpu | grep "Model name"
case ${1:?error or long} in
  error) $PY scripts/memory_error.py "$R"/results/belief/{memory,commit-split}-s[012]/model.pt --out "$R/results/belief/memory_error.json" ;;
  long)
    S=${SLURM_ARRAY_TASK_ID:?}; OUT=$R/results/belief-long
    $PY -m rift.belief --keep memory --seed "$S" --steps 60000 --out "$OUT"
    $PY scripts/memory_error.py "$OUT/memory-s$S/model.pt" --out "$OUT/memory-s$S/memory_error.json" ;;
  *) echo "unknown: $1"; exit 2 ;;
esac
date; echo TASK_DONE
