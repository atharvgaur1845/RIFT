# Environment audit (2026-12-23)

**Stage 0 is not finished.** Hardware and access are audited. The dependency lockfile, config system and end-to-end smoke test do not exist yet.

## Machines

| | Local laptop | `ssh sharanga` |
|---|---|---|
| GPU | RTX 4060 Laptop, 8 GB, idle | V100 32 GB, A100 80 GB, H100 80 GB, H200, RTX Pro 6000 |
| CPU / RAM | i7-13620H, 16 threads / 14 GB (6 GB free) | 64–192 cores per node / 256 GB–1 TB |
| Disk | 63 GB free (86% full) | 138 TB free on both `/home` and `/scratch` |
| Python | 3.14.4, `uv` | 3.11.5 (Anaconda), `uv`, `conda` |
| Scheduler | none | Slurm |
| LaTeX | `pdflatex` present, no `latexmk` | not checked |

PyPI and Hugging Face are both reachable from the sharanga login node. Compute-node network access has not been tested.

## Slurm limits seen for this account

| Partition | GPUs at once | Wall limit | Estimated start for a 1-GPU, 1-hour job |
|---|---|---|---|
| `gpu_h200_8` | 2 | 2 days | 2027-01-02 |
| `gpu_v100_2` | not listed | 3 days | 2027-01-04 |
| `gpu_a100_8` | 2 | 5 days | 2027-01-14 |
| `gpu_h100_4` | 2 | 4 days | 2027-01-18 |
| `gpu_v100_1` | refused: invalid QOS | | |

Estimates come from `sbatch --test-only`, which submits nothing. They assume running jobs use their full time limit, so real starts are often earlier.

## Storage policy

- Code: `~/rift` on sharanga. Large files (datasets, checkpoints, environments, model cache): `$SCRATCH/rift`. Neither exists yet.
- The login is a shared account with unrelated queued and running jobs. RIFT jobs must use the `rift-` name prefix and must never touch other jobs or directories.
- Paths come from environment variables, never from hardcoded machine paths.

## Models already cached on sharanga

Only Qwen2.5-7B-Instruct is complete (`$SCRATCH/models`). The other Qwen folders in the Hugging Face cache are stubs without weights. RIFT downloads its own copies to `$SCRATCH/rift/models`.

## Consequence for the plan

GPU queues may take one to four weeks. The first experiment is therefore sized for the local 8 GB GPU, and sharanga is used for the pretrained-model phase.
