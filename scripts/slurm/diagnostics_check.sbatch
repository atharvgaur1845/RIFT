#!/bin/bash
#SBATCH --job-name=rift-diag-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
# Short check on a compute node: a few training steps of each new network, speed, and a small diagnosis. Results are thrown away.
set -euo pipefail
R=${SCRATCH:-/scratch/$USER}/rift
ENV=$(mktemp -d /dev/shm/rift.XXXXXX)
trap 'rm -r "$ENV"' EXIT
tar xf "$R/envs/cpu-env.tar" -C "$ENV"
PY=$ENV/env/python/bin/python3.12
export PYTHONPATH=src:$ENV/env/site PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 RIFT_FP32=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK CHECK_OUT=$ENV/out
date; hostname; lscpu | grep "Model name"
$PY - <<'P'
import json, os, time
from pathlib import Path
import rift.horizon as h
from rift.diagnostics import diagnose, load
from rift.transition import CARRIES, Transition
h.evaluate = lambda *a: {}
for arm in (*CARRIES, "TS", "US"):
    out, kw = Path(os.environ["CHECK_OUT"]) / arm, {}
    if arm in CARRIES:
        kw = dict(net=lambda: Transition(arm), loss=Transition.loss)
    r = h.run(arm, 0, out, "none" if arm in CARRIES else "rel", n=7 * 1024, steps=28, **kw)
    t = time.time()
    net, _, longest = load(out)
    d = diagnose(net, n=200, longest=longest)
    print(arm, "s/step", round(r["train_seconds"] / 28, 3), "diagnosis s", round(time.time() - t, 1), "keys", list(d[32]["own_restart"]), flush=True)
P
date; echo CHECK_OK
