#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH --requeue
# One model per job. Submit with submit_llm.sh.
# Usage: llm_diagnostic.sbatch run <label>    answer the whole benchmark
#        llm_diagnostic.sbatch smoke <label>  test the pipeline on a few separate items
# Recovery: every finished batch is on disk. Three minutes before the time limit the job stops and queues itself again,
# at most 3 times. It does the same if a run fails while another program is using this GPU. After any other crash nothing
# restarts by itself: read the log, then submit again to continue.
set -euo pipefail
mode=$1 label=$2
export SCRATCH="${SCRATCH:-/scratch/$USER}"  # not exported by the login shell
R=$SCRATCH/rift
CODE=${RIFT_ROOT:-$HOME/rift}
PY=$R/envs/llm/bin/python
export PYTHONPATH=$CODE/src HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=$R/cache/vllm TRITON_CACHE_DIR=$R/cache/triton
echo "== $label $mode, job ${SLURM_JOB_ID:-none}, restart ${SLURM_RESTART_COUNT:-0}, $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv

child=
again() {  # back into the queue, at most 3 times
  if [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then scontrol requeue "$SLURM_JOB_ID" && echo REQUEUED; else echo NOT_REQUEUED; fi
  exit 1
}
on_limit() {
  echo "TIME_LIMIT $(date)"
  [ -n "$child" ] && kill -TERM "$child" 2>/dev/null && wait "$child" || true
  [ "$mode" = run ] && again
  exit 1
}
# After a failure none of our programs is left on the GPU, so any memory still in use belongs to someone else.
ask() {
  local rc=0 used
  bg $PY -m rift.llm.run --model "$model" --items "$OUT/items.jsonl" "$@" || rc=$?
  if [ $rc != 0 ] && [ $rc != 75 ]; then
    sleep "${SETTLE:-20}"
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1)
    echo "run failed ($rc); $used MiB of GPU memory in use by other programs"
    if [ "$used" -gt 2000 ]; then echo GPU_BUSY; again; fi
  fi
  return $rc
}
trap on_limit USR1
bg() { "$@" & child=$!; local rc=0; wait "$child" || rc=$?; child=; return $rc; }  # in the background, so the signal is handled at once

# Importing thousands of small files one by one from Lustre took most of an hour. Read them in parallel first.
warm() { find "$R/envs/llm" "$R/envs/python" -type f \( -name '*.py' -o -name '*.pyc' -o -name '*.so*' \) -print0 | xargs -0 -P 16 -n 64 cat > /dev/null; }
bg warm
date

model=$SCRATCH/$($PY -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["dir"])' "$CODE/src/rift/llm/models.json" "$label")
if [ "$mode" = run ]; then
  OUT=$R/results/llm-v1
  bg $PY -m rift.llm.checks preflight "$label" "$OUT"
  ask --out-dir "$OUT/$label"
  bg $PY -m rift.llm.checks format "$OUT/$label"
elif [ "$mode" = smoke ]; then
  OUT=$R/results/llm-smoke
  T=$OUT/$label-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}
  bg $PY -m rift.llm.checks preflight "$label" "$OUT"
  rc=0; ask --batch 64 --out-dir "$T/interrupted" --stop-after 4 || rc=$?
  [ $rc = 75 ] || { echo "expected a deliberate stop (75), got $rc"; exit 1; }
  wc -l "$T"/interrupted/*.partial
  ask --batch 64 --out-dir "$T/interrupted"
  ask --batch 64 --out-dir "$T/straight"
  bg $PY -m rift.llm.checks compare "$T/interrupted" "$T/straight"
  bg $PY -m rift.llm.checks format "$T/straight"
  cat "$T/straight/symbol_tokens.json"
else
  echo "unknown mode: $mode"; exit 2
fi
echo "ALL_DONE $(date)"
