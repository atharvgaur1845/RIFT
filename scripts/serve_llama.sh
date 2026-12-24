#!/usr/bin/env bash
# Serve a GGUF model on this machine only. Usage: serve_llama.sh LLAMA_DIR MODEL.gguf [PARALLEL] [TOKENS_PER_REQUEST]
set -euo pipefail
dir=$(realpath "$1") model=$2 par=${3:-6} len=${4:-6144}
bin=$(find "$dir" -name llama-server -type f | head -1)
export LD_LIBRARY_PATH="$(find "$dir" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:)"
# The key/value cache is stored in 8 bits so that the parallel requests fit in 8 GB.
exec "$bin" -m "$model" --host 127.0.0.1 --port 8091 -ngl 99 -np "$par" -c $((par * len)) -fa on -ctk q8_0 -ctv q8_0 \
  --cache-ram 1024 --jinja --reasoning-format deepseek --no-context-shift
