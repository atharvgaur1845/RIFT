"""Apply research/LONG_HORIZON.md. Usage: summarise_horizon.py <results dir> positions|need_lr|settings|pilot|confirm"""
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("U", "US", "T", "TS")


def effect(x) -> dict:
    """Mean over five seeds with a 95% t interval and two-sided p value (exact formula for 4 degrees of freedom)."""
    x = np.asarray(x, float)
    if len(x) != 5:
        raise ValueError("the plan uses exactly five seeds")
    se = x.std(ddof=1) / 5**0.5
    t = abs(x.mean()) / max(se, 1e-12)
    k = t * t / (4 + t * t)
    p = 1 - k**0.5 * (1.5 - k / 2)
    return {"mean": x.mean(), "ci": [x.mean() - 2.776445 * se, x.mean() + 2.776445 * se], "per_seed": x.tolist(), "p": max(p, 0.0)}


def confirm(a: dict[str, np.ndarray]) -> dict:
    """a[arm] = state accuracy at 16 statements per seed."""
    h = {"H1_sharing": effect((a["T"] + a["TS"] - a["U"] - a["US"]) / 2), "H2_labels": effect((a["US"] + a["TS"] - a["U"] - a["T"]) / 2)}
    lo, hi = sorted(h.values(), key=lambda e: e["p"])
    lo["p_holm"] = min(1.0, 2 * lo["p"])
    hi["p_holm"] = max(lo["p_holm"], hi["p"])
    for e in h.values():
        e["supported"] = bool(e["mean"] >= 0.05 and e["ci"][0] > 0 and e["p_holm"] < 0.05)
    return h | {"interaction": effect((a["TS"] - a["US"]) - (a["T"] - a["U"])), "extrapolates": {k: bool(v.min() >= 0.9) for k, v in a.items()}}


def low_lr(root: Path, best: str) -> bool:
    """Pilot step 3: is any arm below 90% at 8 statements at the first learning rate?"""
    return any(json.loads((root / f"pilot-{best}-{a}/result.json").read_text())["metrics"]["8"]["state_acc"] < 0.9 for a in ARMS)


def settings(acc8: dict[str, dict[str, float]], acc16: dict[str, dict[str, float]]) -> dict:
    """acc[arm][lr]. Learning rate per arm by accuracy at 8 statements, then whether the outcome at 16 is open."""
    lr = {a: max(acc8[a], key=acc8[a].get) for a in ARMS}
    end = {a: acc16[a][lr[a]] for a in ARMS}
    gap = max(abs(end[t] - end[u]) for t in ("T", "TS") for u in ("U", "US"))
    return {"lr": lr, "state_acc_16": end, "confirm": any(0.05 <= v <= 0.95 for v in end.values()) or gap >= 0.05}


def main(root: Path, stage: str) -> None:
    load = lambda name: json.loads((root / name / "result.json").read_text())
    acc = lambda r, length: r["metrics"][str(length)]["state_acc"]
    if stage == "positions":
        score = {p: np.mean([acc(load(f"pilot-{p}-{a}"), n) for a in ("TS", "US") for n in (12, 16)]) for p in ("rel", "rand")}
        best = max(score, key=score.get)
        (root / "positions.json").write_text(json.dumps({"best": best, "score": score}, indent=1))
        print(best)
        return
    if stage in ("need_lr", "settings"):
        best = json.loads((root / "positions.json").read_text())["best"]
        if stage == "need_lr":
            print("yes" if low_lr(root, best) else "no")
            return
        lrs = {"1e-3": ""} | ({"3e-4": "-lr3e-4"} if low_lr(root, best) else {})
        table = {n: {a: {lr: acc(load(f"pilot-{best}-{a}{tag}"), n) for lr, tag in lrs.items()} for a in ARMS} for n in (8, 16)}
        rep = {"positions": best} | settings(table[8], table[16])
        (root / "settings.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
        return
    names = sorted(p.parent.name for p in root.glob(f"{'pilot' if stage == 'pilot' else 'main'}-*/result.json"))
    runs = {n: load(n) for n in names}
    for s in {r["config"]["seed"] for r in runs.values()}:
        assert len({r["data_digest"] for r in runs.values() if r["config"]["seed"] == s}) == 1, "arms trained on different programs"
    rep = {"runs": {n: {length: {k: m[k] for k in ("state_acc", "quad_both", "state_acc_8_loops") if k in m} |
                        {k: m[k]["acc"] for k in ("overwrite", "accumulate")} for length, m in r["metrics"].items()} for n, r in runs.items()}}
    if stage == "confirm":
        rep |= confirm({a: np.array([acc(runs[f"main-{a}-s{s}"], 16) for s in range(1, 6)]) for a in ARMS})
    (root / f"{stage}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
