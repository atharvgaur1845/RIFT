"""Run a list of training jobs one after another. Finished jobs are skipped, so it can be restarted.

Usage: python scripts/run_jobs.py experiments/configs/<name>.json
Config: {"out": dir, "common": {flag: value}, "jobs": [{"name": ..., flag: value, ...}]}
"""
import json
import subprocess
import sys
import time
from pathlib import Path


def flags(d: dict) -> list[str]:
    out = []
    for k, v in d.items():
        if v is True:
            out.append(f"--{k}")
        elif v is not False:
            out += [f"--{k}", str(v)]
    return out


def main(path: str) -> None:
    cfg = json.loads(Path(path).read_text())
    root, failed = Path(cfg["out"]), []
    for n, job in enumerate(cfg["jobs"], 1):
        job = dict(job)
        out = root / job.pop("name")
        if (out / "result.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        t = time.time()
        with open(out / "train.log", "a") as log:
            code = subprocess.run([sys.executable, "-m", "rift.train", *flags({**cfg["common"], **job}), "--out", str(out)],
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"[{n}/{len(cfg['jobs'])}] {out.name} exit={code} {time.time() - t:.0f}s", flush=True)
        if code:
            failed.append(out.name)
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main(sys.argv[1])
