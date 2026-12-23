#!/bin/bash
# Installs the environment, then downloads the models.
set -u
export SCRATCH="${SCRATCH:-/scratch/$USER}"  # not exported by the login shell
cd $SCRATCH/rift
export UV_CACHE_DIR=$SCRATCH/rift/cache/uv UV_PYTHON_INSTALL_DIR=$SCRATCH/rift/envs/python UV_LINK_MODE=copy
[ -x envs/llm/bin/python ] || uv venv --python 3.12 envs/llm
uv pip install --python envs/llm/bin/python vllm==0.23.0 && echo INSTALL_OK || { echo INSTALL_FAILED; exit 1; }
exec ./fetch.sh  # fetch_models.sh, copied here
