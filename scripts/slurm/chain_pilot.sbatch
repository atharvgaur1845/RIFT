#!/bin/bash
#SBATCH -J rift-chain-qwen3-8b
#SBATCH --nodes=1
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
# Continue the full pilot from its last checkpoint, with the same model file, program and settings as on the laptop.
# The job may wait in several queues at once. The first one with a working server removes the others; the lock stops two from running together.
# Usage: sbatch -p PARTITION [--gres=gpu:1] -c CPUS --mem=.. -t .. -o LOG chain_pilot.sbatch
set -euo pipefail
R=${SCRATCH:-/scratch/$USER}/rift
CODE=${RIFT_CHAIN:-$HOME/rift/chain}
OUT=$R/results/db-chain-qwen3-8b
echo "== job $SLURM_JOB_ID on $(hostname), $SLURM_JOB_PARTITION, $(date)"
exec 9> "$OUT/lock"
flock -n 9 || { echo "another copy is already running"; exit 0; }
if [ -f "$OUT/report.json" ]; then echo "already finished"; exit 0; fi

nv=; if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then nv=--nv; nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv; fi
port=$((20000 + SLURM_JOB_ID % 20000))
bin=$(find "$R/llama/b13694" -name llama-server -type f | head -n 1)
libs=$(find "$R/llama/b13694" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:)
apptainer exec $nv --bind "$R" --env "LD_LIBRARY_PATH=$libs:/.singularity.d/libs" "$R/llama/ubuntu24.sif" "$bin" \
  -m "$R/models/Qwen3-8B-GGUF-7c41481/Qwen3-8B-Q4_K_M.gguf" --host 127.0.0.1 --port "$port" -ngl 99 -np 4 -c 36864 -t "$SLURM_CPUS_PER_TASK" \
  -fa on -ctk q8_0 -ctv q8_0 --cache-ram 1024 --jinja --reasoning-format deepseek --no-context-shift > "$R/logs/chain-server-$SLURM_JOB_ID.log" 2>&1 9>&- &
server=$!
pilot=
stop() { [ -n "$pilot" ] && kill "$pilot" 2>/dev/null || true; kill "$server" 2>/dev/null || true; }
trap stop EXIT
on_limit() {  # every finished chunk is saved, so queue again and continue, at most 5 times
  echo "TIME_LIMIT $(date)"; stop
  [ "${SLURM_RESTART_COUNT:-0}" -lt 5 ] && scontrol requeue "$SLURM_JOB_ID" && echo REQUEUED
  exit 1
}
trap on_limit USR1
for _ in $(seq 180); do curl -sf "http://127.0.0.1:$port/health" > /dev/null && break; kill -0 $server || { echo SERVER_FAILED; exit 1; }; sleep 5; done
curl -sf "http://127.0.0.1:$port/health"; echo
if [ -n "$nv" ]; then grep -m 3 -iE "CUDA0|offloaded" "$R/logs/chain-server-$SLURM_JOB_ID.log" || echo "WARNING: the server log does not mention the GPU"; fi

# The model answers here, so the copies in other queues are no longer needed.
for j in $(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t PD -o %A | sort -u); do
  [ "$j" = "$SLURM_JOB_ID" ] || scancel --state=PENDING "$j"
done

PYTHONUNBUFFERED=1 PYTHONPATH=$CODE/src "$R/envs/llm/bin/python" -m rift.db.pilot --server "http://127.0.0.1:$port" --model Qwen3-8B-Q4_K_M \
  --depth 6 --seed 20261226 --pairs 100 --stop-from 60 --harmful 30 --chunk 5 --batch 4 --max-new 6500 --out "$OUT" 9>&- &
pilot=$!
wait $pilot
echo "ALL_DONE $(date)"
