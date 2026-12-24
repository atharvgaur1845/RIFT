#!/bin/bash
# Installs the environment, then downloads the models. Run it from the copy of the repository on the cluster.
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
export SCRATCH="${SCRATCH:-/scratch/$USER}"  # not exported by the login shell
export UV_CACHE_DIR=$SCRATCH/rift/cache/uv UV_PYTHON_INSTALL_DIR=$SCRATCH/rift/envs/python UV_LINK_MODE=copy
mkdir -p "$SCRATCH/rift"/{envs,logs,models,results}
cd "$SCRATCH/rift"
[ -x envs/llm/bin/python ] || uv venv --python 3.12 envs/llm
uv pip install --python envs/llm/bin/python vllm==0.23.0
echo INSTALL_OK
exec "$here/fetch_models.sh"
