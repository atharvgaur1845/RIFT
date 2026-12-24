#!/bin/bash
# Downloads the models of the main experiment at the revisions pinned in src/rift/llm/models.json.
set -euo pipefail
list=$(dirname "$(readlink -f "$0")")/../../src/rift/llm/models.json
export SCRATCH="${SCRATCH:-/scratch/$USER}"  # not exported by the login shell
export HF_HOME=$SCRATCH/rift/cache/hf
bin=$SCRATCH/rift/envs/llm/bin
failed=0
while read -r repo revision dir; do
  "$bin/hf" download "$repo" --revision "$revision" --local-dir "$SCRATCH/$dir" --exclude "*.bin" --max-workers 4 \
    < /dev/null > "$SCRATCH/rift/logs/dl-${repo#*/}.log" 2>&1 && echo "$repo OK" || { echo "$repo FAILED"; failed=1; }
done < <("$bin/python" -c 'import json, sys
for m in json.load(open(sys.argv[1])).values():
    if m["role"] == "main": print(m["repo"], m["revision"], m["dir"])' "$list")
exit $failed
