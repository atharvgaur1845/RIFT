"""Where does a rollout fail? Restart it every k steps from the true state or from the model's own prediction.

refresh k=1 with true states is teacher forcing; no refresh is free running (research/DIAGNOSTIC_EXPERIMENTS.md).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import make_groups, rule_splits
from .horizon import ARMS, MAX_LEN, Net, predict
from .semantics import family_ids, rule_ids
from .serial import trace
from .transition import CARRIES, Transition

LENGTHS, EVERY, SEEDS = (4, 8, 12, 16, 24, 32), (1, 2, 4, 8), {"val": 43_001, "test": 44_001}


def segment(rule: np.ndarray, prog: np.ndarray, a: int, b: int) -> np.ndarray:
    """The statements executed in steps a..b-1, kept in program order."""
    length = prog.shape[1]
    return np.where((rule[:, 4] == 0)[:, None, None], prog[:, a:b], prog[:, length - b:length - a])


def rollout(net: nn.Module, state: np.ndarray, rule: np.ndarray, prog: np.ndarray, every: int, truth: np.ndarray | None = None) -> np.ndarray:
    """Predicted state after each step (n, L, 4), restarted every `every` steps from `truth`, or from the prediction if None.

    Steps that the network has no read-out for are -1.
    """
    n, length = prog.shape[:2]
    out, s = np.full((n, length, state.shape[1]), -1), state
    for a in range(0, length, every):
        b = min(a + every, length)
        fin, mid = predict(net, s, rule, segment(rule, prog, a, b))
        out[:, a:a + mid.shape[1]] = mid
        out[:, b - 1] = fin.argmax(-1).cpu().numpy()  # an unshared network reads out only its first 8 steps
        s = out[:, b - 1] if truth is None else truth[:, b - 1]
    return out


def diagnose(net: nn.Module, split: str = "val", n: int = 5000, lengths=LENGTHS, longest: int | None = None) -> dict:
    """`longest`: the longest segment the network can represent (random positions have 16 slots)."""
    net.eval()
    out = {}
    for length in lengths:
        g = make_groups([SEEDS[split], length], n, 1, 1, rule_splits()[split], length)
        rule, prog = g.rule[:, 0], g.prog[:, 0]
        steps, info = trace(rule, prog, g.state)
        right = lambda x: (x == steps).all(-1)
        r = {"n": n, "true_refresh": {}, "own_restart": {}}
        for k in [k for k in EVERY if k < length] + [length]:
            if longest and k > longest:
                continue
            name = "none" if k == length else k
            r["true_refresh"][name] = float(right(rollout(net, g.state, rule, prog, k, steps))[:, -1].mean())
            own = right(rollout(net, g.state, rule, prog, k))
            r["own_restart"][name] = float(own[:, -1].mean())
            if k == length:
                ok, d, fam = own[:, -1], info["depth"].max(1), family_ids(rule_ids(rule))
                r |= {"free_after_step": own.mean(0).tolist(),
                      "free_by_depth": {int(x): [float(ok[d == x].mean()), int((d == x).sum())] for x in np.unique(d)},
                      "free_by_write": {w: float(ok[rule[:, 3] == i].mean()) for i, w in enumerate(("overwrite", "accumulate"))},
                      "free_by_family": {int(f): float(ok[fam == f].mean()) for f in np.unique(fam)}}
        teacher = right(rollout(net, g.state, rule, prog, 1, steps))
        r["teacher_after_step"] = teacher.mean(0).tolist()
        r["product_of_steps"] = float(teacher.mean(0).prod())  # expected if errors were independent and never repaired
        if "none" in r["own_restart"]:
            r["compounding"] = r["true_refresh"][1] - r["own_restart"]["none"]
        out[length] = r
    return out


def load(folder: Path) -> tuple[nn.Module, dict, int | None]:
    c = json.loads((folder / "result.json").read_text())["config"]
    net = Transition(c["arm"]) if c["arm"] in CARRIES else Net(ARMS[c["arm"]][0], c["positions"])
    net.load_state_dict(torch.load(folder / "model.pt", weights_only=True, map_location="cpu"))
    return net.to("cuda" if torch.cuda.is_available() else "cpu"), c, MAX_LEN if c["positions"] == "rand" else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, nargs="+", help="folders with result.json and model.pt")
    ap.add_argument("--split", choices=SEEDS, default="val")
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    for folder in a.run:
        net, config, longest = load(folder)
        res = {"config": config, "split": a.split, "fp32": os.environ.get("RIFT_FP32") == "1", "by_length": diagnose(net, a.split, a.n, longest=longest)}
        tmp = folder / "diagnosis.tmp"
        tmp.write_text(json.dumps(res, indent=1))
        os.replace(tmp, folder / "diagnosis.json")
        for k, v in res["by_length"].items():
            print(folder.name, k, "true", v["true_refresh"], "own", v["own_restart"], flush=True)
