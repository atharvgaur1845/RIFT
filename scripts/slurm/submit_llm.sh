#!/bin/bash
# Submit one model as one job, after checking its files on the login node.
# Usage: submit_llm.sh <partition> run|smoke <label> [more sbatch options]    labels: src/rift/llm/models.json
set -euo pipefail
partition=$1 mode=$2 label=$3; shift 3
here=$(dirname "$(readlink -f "$0")")
export SCRATCH="${SCRATCH:-/scratch/$USER}" RIFT_ROOT=$(readlink -f "$here/../..")
R=$SCRATCH/rift
case $mode in run) set_=llm-v1 want=main;; smoke) set_=llm-smoke want=smoke;; *) echo "mode must be run or smoke"; exit 2;; esac
out=$(PYTHONPATH=$RIFT_ROOT/src "$R/envs/llm/bin/python" -m rift.llm.checks preflight "$label" "$R/results/$set_")
echo "$out"
grep -q "\"role\": \"$want\"" <<< "$out" || { echo "$label is not meant for '$mode'"; exit 2; }
name=rift-$mode-$label
if [ -n "$(squeue -h -u "$USER" -n "$name" -o %i)" ]; then echo "$name is already queued or running"; exit 1; fi
sbatch -p "$partition" -J "$name" -o "$R/logs/%x-%j.out" --export=ALL "$@" "$here/llm_diagnostic.sbatch" "$mode" "$label"
