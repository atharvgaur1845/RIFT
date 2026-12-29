"""Error of a trained network's forecast by the number of earlier uses of the symbol (research/BELIEF_EXPERIMENT.md).

error: KL(exact forecast || network), both given everything seen so far in a true trajectory.
leak:  probability the network gives to values that no remaining rule allows.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from rift import uncertain as U
from rift.belief import CODES, M, Net, tensors, trajectories

GROUPS = {"0": (0, 0), "1-3": (1, 3), "4-7": (4, 7), "8-15": (8, 15), "16+": (16, 99)}


def exact_forecasts(a, b, old, new, sym, write, ex) -> tuple[np.ndarray, np.ndarray]:
    """Exact forecasts (n, L, 10) given all earlier results, and the earlier uses (n, L) of each step's symbol."""
    n, length = a.shape
    ok, row, used = U.consistent(ex), np.arange(n), np.zeros((n, U.S), int)
    p, uses = np.zeros((n, length, M)), np.zeros((n, length), int)
    for t in range(length):
        i = sym[:, t]
        value = (U.TABLE[:, a[:, t], b[:, t]].T + (write * old[:, t])[:, None]) % M  # (n, K)
        now = ok[row, i]
        for k in range(U.K):
            p[row, t, value[:, k]] += now[:, k]
        p[:, t] /= now.sum(-1, keepdims=True)
        uses[:, t] = used[row, i]
        used[row, i] += 1
        ok[row, i] = now & (value == new[:, t, None])
    return p, uses


@torch.no_grad()
def forecasts(net: Net, a: Tensor, b: Tensor, old: Tensor, new: Tensor, sym: Tensor, write: Tensor, ex: Tensor) -> Tensor:
    """The network's log-forecasts (n, L, 10) on the same histories."""
    n, length = a.shape
    row, out = torch.arange(n), []
    if net.keep == "commit":
        table, belief = net.table(), net.codes(ex.flatten(0, 1)).view(n, U.S, net.n_codes).clone()
    else:
        mem = net.first.expand(n, U.S, -1).clone()
    for t in range(length):
        i = sym[:, t]
        if net.keep == "commit":
            each = table[:, write, a[:, t], b[:, t], old[:, t]].transpose(0, 1)  # (n, codes, 10)
            now = belief[row, i].log_softmax(-1)
            out.append((now[..., None] + each).logsumexp(1))
            belief[row, i] = now + each[row, :, new[:, t]]
        else:
            out.append(net.predict(a[:, t], b[:, t], old[:, t], write, ex[row, i], mem[row, i]).float().log_softmax(-1))
            if net.keep == "memory":
                mem[row, i] = net.update(mem[row, i], a[:, t], b[:, t], old[:, t], write, new[:, t])
    return torch.stack(out, 1)


def summary(p: np.ndarray, uses: np.ndarray, logq: np.ndarray) -> dict:
    error = np.where(p > 0, p * (np.log(np.where(p > 0, p, 1)) - logq), 0).sum(-1)
    leak = np.where(p > 0, 0, np.exp(logq)).sum(-1)
    res = {"groups": {}, "by_use": []}
    for name, (lo, hi) in GROUPS.items():
        g = (uses >= lo) & (uses <= hi)
        res["groups"][name] = {"n": int(g.sum()), "error": float(error[g].mean()), "leak": float(leak[g].mean())}
    for j in range(uses.max() + 1):
        g = uses == j
        if g.any():
            res["by_use"].append([j, int(g.sum()), float(error[g].mean()), float(leak[g].mean())])
    res["ratio"] = res["groups"]["8-15"]["error"] / max(res["groups"]["1-3"]["error"], 1e-12)
    res["explainable"] = float((1 - leak).prod(1).mean())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    x = trajectories(np.random.default_rng([U.EVAL_SEEDS["val"], 6, 32]), a.n, 32, np.ones(a.n, int))
    (p, uses), data, res = exact_forecasts(*x), tensors(x, "cpu"), {}
    for path in a.models:
        weights = torch.load(path, weights_only=True, map_location="cpu")
        keep = "commit" if "code.weight" in weights else "memory" if "cell.weight_ih" in weights else "none"
        net = Net(keep, codes=len(weights["code.weight"]) if keep == "commit" else CODES)
        net.load_state_dict(weights)
        r = res[f"{path.parent.parent.name}/{path.parent.name}"] = summary(p, uses, forecasts(net.eval(), *data).numpy())
        print(path.parent.parent.name, path.parent.name, "ratio", round(r["ratio"], 2), "explainable", round(r["explainable"], 3))
        for k, v in r["groups"].items():
            print(f"   uses {k:5} n {v['n']:6} error {v['error']:.5f} leak {v['leak']:.5f}")
    a.out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
