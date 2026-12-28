#!/bin/bash
#SBATCH --job-name=rift-fix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=250G
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
# Short comparison of repairs for the `commit` network (research/BELIEF_EXPERIMENT.md, "Repairing commit").
# Three variants, three seeds, 14 cores each, side by side, then the codes of every model. Finished runs are skipped.
#   sbatch -p <partition> -o $SCRATCH/rift/logs/%x-%j.out scripts/slurm/commit_fix_cpu.sbatch
# Short check: sbatch -p compute -c 16 --mem=60G -t 00:20:00 -o ... scripts/slurm/commit_fix_cpu.sbatch check
set -euo pipefail
R=${SCRATCH:-/scratch/${USER:?}}/rift
ENV=$(mktemp -d /dev/shm/rift.XXXXXX)  # PyTorch crashed when loaded from Lustre, so run it from memory
trap 'rm -r "${ENV:?}"' EXIT
tar xf "$R/envs/cpu-env.tar" -C "$ENV"
PY=$ENV/env/python/bin/python3.12
export PYTHONPATH=src:$ENV/env/site PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
date; hostname; lscpu | grep "Model name"
if [ "${1:-}" = check ]; then
  export OMP_NUM_THREADS=14
  T=$R/results/fix-check-${SLURM_JOB_ID:?}
  for f in plain more split; do
    $PY -c 'import resource, runpy, sys; sys.argv[0] = "belief"; runpy.run_module("rift.belief", run_name="__main__"); print("PEAK_GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1))' \
      --keep commit --fix $f --no-choices --seed 10 --steps 15 --out "$T"
  done
  $PY scripts/inspect_codes.py "$T"/commit*/model.pt --out "$T/codes.json" | grep picked\ at
  echo CHECK_OK; exit
fi
OUT=$R/results/fix
mapfile -t CORES < <($PY -c 'import os; print(*sorted(os.sched_getaffinity(0)), sep="\n")')
pids=() names=() at=0
for s in 10 11 12; do for f in plain more split; do
  mine=$(IFS=,; echo "${CORES[*]:at:14}"); at=$((at + 14))
  ( export OMP_NUM_THREADS=14; taskset -cp "$mine" $BASHPID
    $PY -m rift.belief --keep commit --fix $f --no-choices --seed $s --steps 6000 --out "$OUT"; date; echo TASK_DONE ) \
    >> "$R/logs/$SLURM_JOB_NAME-${SLURM_JOB_ID}_$f-s$s.out" 2>&1 &
  pids+=($!); names+=("$f-s$s")
done; done
failed=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "${names[$i]} FAILED"; failed=1; }; done
OMP_NUM_THREADS=14 $PY scripts/inspect_codes.py "$OUT"/commit*/model.pt --out "$OUT/codes.json"
date; echo "ALL_FINISHED failed=$failed"
exit $failed
