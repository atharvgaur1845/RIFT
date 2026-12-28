#!/bin/bash
#SBATCH --job-name=rift-codes
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
# sbatch -p compute -o $SCRATCH/rift/logs/%x-%j.out scripts/slurm/inspect_codes.sbatch
set -euo pipefail
R=${SCRATCH:-/scratch/${USER:?}}/rift
ENV=$(mktemp -d /dev/shm/rift.XXXXXX)
trap 'rm -r "${ENV:?}"' EXIT
tar xf "$R/envs/cpu-env.tar" -C "$ENV"
export PYTHONPATH=src:$ENV/env/site PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
"$ENV/env/python/bin/python3.12" scripts/inspect_codes.py "$R"/results/belief/commit-s*/model.pt --out "$R/results/belief/codes.json"
echo CODES_OK
