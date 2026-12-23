"""Confirmatory analysis: paired bootstrap over seeds and held-out rule systems."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "research"))
from falsification import Result, decide  # noqa: E402

from .semantics import family_ids  # noqa: E402


def load(root: Path, arm: str) -> tuple[list[dict], np.ndarray, dict]:
    runs = sorted(root.glob(f"{arm}-s*/result.json"))
    if not runs:
        raise FileNotFoundError(f"no finished runs for {arm} in {root}")
    raws = [np.load(r.parent / "quads.npz") for r in runs]
    meta = {k: raws[0][k] for k in ("kind", "cluster")}
    for r in raws:
        if not all((r[k] == v).all() for k, v in meta.items()):
            raise ValueError("runs were scored on different quads")
    return [json.loads(r.read_text()) for r in runs], np.stack([r["both"] for r in raws]).astype(float), meta


def balanced(x: np.ndarray, kind: np.ndarray, w: np.ndarray) -> float:
    """Mean over clause kinds of the weighted mean within each kind."""
    return float(np.mean([np.average(x[kind == k], weights=w[kind == k]) for k in range(3)]))


def bootstrap(diff: np.ndarray, kind: np.ndarray, cluster: np.ndarray, n: int = 5000, seed: int = 0):
    """diff: (seeds, quads). Resamples seeds and clusters together. Returns mean and 95% interval."""
    rng = np.random.default_rng(seed)
    names, idx = np.unique(cluster, return_inverse=True)
    c, s = len(names), len(diff)
    num = np.zeros((s, 3, c))
    den = np.zeros((3, c))
    for k in range(3):
        m = kind == k
        den[k] = np.bincount(idx[m], minlength=c)
        for i in range(s):
            num[i, k] = np.bincount(idx[m], weights=diff[i, m], minlength=c)
    stats = np.empty(n)
    for b in range(n):
        w = np.bincount(rng.integers(0, c, c), minlength=c)
        si = rng.integers(0, s, s)
        stats[b] = np.mean((num[si].mean(0) @ w) / (den @ w))
    return balanced(diff.mean(0), kind, np.ones(len(kind))), *np.percentile(stats, [2.5, 97.5])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--baseline", choices=("E1", "E2"), required=True, help="chosen on validation")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows, both = {}, {}
    for arm in ("E0", "E1", "E2", "E3", "E4", "E5"):
        runs, both[arm], meta = load(a.root, arm)
        keys = [k for k, v in runs[0]["metrics"].items() if isinstance(v, float)]
        rows[arm] = {k: [float(np.mean(v := [r["metrics"][k] for r in runs])), float(np.std(v, ddof=1))] for k in keys}
        rows[arm]["seeds"] = len(runs)
        rows[arm]["quad_by_kind"] = {k: float(np.mean([r["metrics"]["quad_both_by_kind"][k] for r in runs]))
                                     for k in runs[0]["metrics"]["quad_both_by_kind"]}
    if len({len(v) for v in both.values()}) != 1:
        raise ValueError("arms have different numbers of seeds")
    fam = family_ids(meta["cluster"])
    contrast = lambda x, y: dict(zip(("diff", "low", "high"), map(float, bootstrap(both[x] - both[y], meta["kind"], meta["cluster"]))))
    gain, low, high = bootstrap(both["E4"] - both[a.baseline], meta["kind"], meta["cluster"])
    res = Result(float(gain), float(low), float(high), rows["E4"]["quad_both"][0],
                 max(r["iid_state_acc"][0] for r in rows.values() if "iid_state_acc" in r))
    report = {
        "verdict": decide(res).value, "baseline": a.baseline, "result": vars(res), "arms": rows,
        "sensitivity_family_clusters": dict(zip(("diff", "low", "high"), map(float, bootstrap(both["E4"] - both[a.baseline], meta["kind"], fam)))),
        "exploratory": {f"{x}-{y}": contrast(x, y) for x, y in (("E1", "E0"), ("E2", "E1"), ("E3", "E1"), ("E4", "E3"), ("E4", "E1"), ("E4", "E2"), ("E5", "E4"))},
    }
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
