#!/bin/bash
#SBATCH --job-name=rift-llm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --open-mode=append
# Usage: sbatch -p <partition> -o $SCRATCH/rift/logs/%x-%j.out llm_diagnostic.sbatch <label>=<model path> ...
# Each model is loaded once and answers both modes; the first one also runs a format check.
# Finished outputs are skipped, so jobs can be resubmitted.
set -euo pipefail
export SCRATCH="${SCRATCH:-/scratch/$USER}"  # not exported by the login shell
R=$SCRATCH/rift
PY=$R/envs/llm/bin/python
OUT=$R/results/llm-v1
export PYTHONPATH=$HOME/rift/src HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=$R/cache/vllm TRITON_CACHE_DIR=$R/cache/triton
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# Importing thousands of small files one by one from Lustre took most of an hour. Read them in parallel first.
date
find "$R/envs" -type f \( -name '*.py' -o -name '*.pyc' -o -name '*.so*' \) -print0 | xargs -0 -P 16 -n 64 cat > /dev/null
date
smoke=--smoke
for spec in "$@"; do
  $PY -m rift.llm.run --model "${spec#*=}" --items "$OUT/items.jsonl" --out-dir "$OUT/${spec%%=*}" $smoke
  smoke=
  date
done
echo ALL_DONE
