#!/bin/bash
#SBATCH --job-name=rift-split
#SBATCH --array=0-2
#SBATCH --cpus-per-task=16
#SBATCH --mem=30G
#SBATCH --time=24:00:00
#SBATCH --open-mode=append
# Full rerun of `commit` with the `split` repair, one seed per task (research/BELIEF_EXPERIMENT.md). Finished runs are skipped.
#   sbatch -p compute -o $SCRATCH/rift/logs/%x-%A_s%a.out scripts/slurm/commit_split_cpu.sbatch
set -euo pipefail
R=${SCRATCH:-/scratch/${USER:?}}/rift
ENV=$(mktemp -d /dev/shm/rift.XXXXXX)  # PyTorch crashed when loaded from Lustre, so run it from memory
trap 'rm -r "${ENV:?}"' EXIT
tar xf "$R/envs/cpu-env.tar" -C "$ENV"
PY=$ENV/env/python/bin/python3.12
export PYTHONPATH=src:$ENV/env/site PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=14
date; hostname; lscpu | grep "Model name"
S=${SLURM_ARRAY_TASK_ID:?}
$PY -m rift.belief --keep commit --fix split --seed "$S" --out "$R/results/belief"
$PY scripts/inspect_codes.py "$R/results/belief/commit-split-s$S/model.pt" --out "$R/results/belief/commit-split-s$S/codes.json"
date; echo TASK_DONE
