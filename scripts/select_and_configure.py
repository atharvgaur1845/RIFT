"""Pick loss weights and the baseline on validation quads, then write the confirmatory config."""
import json
from pathlib import Path

runs = [json.loads(p.read_text()) for p in Path("experiments/results/tune").glob("*/result.json")]
assert all(r["config"]["split"] == "val" for r in runs)
best = {arm: max((r for r in runs if r["config"]["arm"] == arm), key=lambda r: r["metrics"]["quad_both"]) for arm in ("E1", "E2", "E4")}
weight = {a: best[a]["config"]["weight"] for a in ("E2", "E4")}
weight["E5"] = weight["E4"]
baseline = max(("E1", "E2"), key=lambda a: best[a]["metrics"]["quad_both"])
cfg = {
    "baseline": baseline,
    "validation_quad_both": {a: r["metrics"]["quad_both"] for a, r in best.items()},
    "out": "experiments/results/main",
    "common": {"layers": 4, "batch": 1024, "steps": 8000, "compile": True, "n": 262144, "lr": 0.001, "split": "test"},
    "jobs": [{"name": f"{a}-s{s}", "arm": a, "seed": s, "weight": weight.get(a, 0.0)}
             for s in range(1, 6) for a in ("E1", "E2", "E4", "E3", "E0", "E5")],
}
Path("experiments/configs/main.json").write_text(json.dumps(cfg, indent=1))
print(baseline, weight, cfg["validation_quad_both"])
