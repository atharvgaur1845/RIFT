#!/bin/bash
# Waits for the environment, then downloads public models one at a time.
set -u
export SCRATCH="${SCRATCH:-/scratch/$USER}"  # not exported by the login shell
cd $SCRATCH/rift


export HF_HOME=$SCRATCH/rift/cache/hf
for m in Qwen2.5-3B-Instruct Qwen3-8B Qwen2.5-14B-Instruct; do
  envs/llm/bin/hf download Qwen/$m --local-dir models/$m --exclude "*.bin" --max-workers 4 > logs/dl-$m.log 2>&1 && echo "$m OK" || echo "$m FAILED"
done
echo FETCH_DONE
