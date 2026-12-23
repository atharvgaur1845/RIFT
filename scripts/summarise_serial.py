"""Apply the decision rule in research/SERIAL_COMPUTATION.md. Usage: summarise_serial.py <results dir>"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
load = lambda name: json.loads((root / name / "result.json").read_text())
arms = {a: [load(f"{a}-s{s}") for s in (1, 2, 3)] for a in ("A1", "A2", "A1d", "A3", "A4", "R")}
for s in range(3):
    assert len({r[s]["data_digest"] for r in arms.values()}) == 1, "arms trained on different programs"
deep = {a: [r["metrics"]["deep_state_acc"]["acc"] for r in rs] for a, rs in arms.items()}


def passes(a, b):
    d = [x - y for x, y in zip(deep[a], deep[b])]
    return {"mean_gain": sum(d) / 3, "per_seed": d, "pass": sum(d) / 3 >= 0.05 and min(d) > 0}


avg = lambda rs, f: sum(f(r["metrics"]) for r in rs) / 3
rep = {
    "arms": {a: {
        "deep_state_acc": sum(deep[a]) / 3, "per_seed": deep[a], "state_acc": avg(rs, lambda m: m["state_acc"]["acc"]),
        "by_depth": {k: avg(rs, lambda m: m["by_depth"][k]["acc"]) for k in rs[0]["metrics"]["by_depth"]},
        "by_dependency": {k: [avg(rs, lambda m: m["by_dependency"][k]["acc"]), v["n"]] for k, v in rs[0]["metrics"]["by_dependency"].items()},
        "quad_both": avg(rs, lambda m: m["quad_both"]), "quad_both_deep": avg(rs, lambda m: m["quad_both_deep"]),
        "params": rs[0]["params"], "train_seconds": sum(r["train_seconds"] for r in rs) / 3} for a, rs in arms.items()},
    "against_A1": {a: passes(a, "A1") for a in ("A2", "A3", "A4", "A1d", "R")},
    "against_A1d": {a: passes(a, "A1d") for a in ("A3", "A4")},
    "grid": {g: {k: load(f"grid-{g}")["metrics"][k]["acc"] for k in ("deep_state_acc", "state_acc")} |
             {"by_depth": {k: v["acc"] for k, v in load(f"grid-{g}")["metrics"]["by_depth"].items()}}
             for g in ("256k-8k", "256k-12k", "1M-8k", "1M-12k")},
}
rep["worth_confirming"] = [a for a in ("A2", "A3", "A4") if rep["against_A1"][a]["pass"] and (a == "A2" or rep["against_A1d"][a]["pass"])]
(root / "report.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
