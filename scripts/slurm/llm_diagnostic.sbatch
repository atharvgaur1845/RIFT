#!/bin/bash
#SBATCH --job-name=rift-llm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --open-mode=append
# Usage: sbatch -p <partition> -o $SCRATCH/rift/logs/%x-%j.out llm_diagnostic.sbatch <label>=<model path> ...
# Smoke test first, then every model in both modes. Finished outputs are skipped, so jobs can be resubmitted.
set -euo pipefail
export SCRATCH="${SCRATCH:-/scratch/$USER}"  # not exported by the login shell
R=$SCRATCH/rift
PY=$R/envs/llm/bin/python
OUT=$R/results/llm-v1
export PYTHONPATH=$HOME/rift/src HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=$R/cache/vllm TRITON_CACHE_DIR=$R/cache/triton
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
SMOKE=$(mktemp -d)
first=${1#*=}
$PY -m rift.llm.run --model "$first" --items $OUT/items.jsonl --mode reason --limit 24 --out "$SMOKE/reason.jsonl"
$PY - "$SMOKE/reason.jsonl" <<'PYEOF'
import json, sys
from rift.llm.analyse import parse
rows = [json.loads(x) for x in open(sys.argv[1])]
bad = sum(parse(r["text"], "reason")["answer"] is None for r in rows) / len(rows)
print(f"smoke: {len(rows)} responses, {bad:.1%} unparsed")
print(rows[0]["text"][-600:])
sys.exit(bad > 0.25)
PYEOF
for spec in "$@"; do
  for mode in direct reason; do
    $PY -m rift.llm.run --model "${spec#*=}" --items $OUT/items.jsonl --mode $mode --out "$OUT/${spec%%=*}/$mode.jsonl"
  done
done
echo ALL_DONE
