"""Metrics on fixed evaluation sets. Predictors never receive oracle outcomes."""
from __future__ import annotations

import numpy as np
import torch

from .data import KINDS, Groups, Quads, make_groups, make_quads, rule_splits
from .model import Predictor, expected_utility
from .semantics import M

EVAL_SEEDS = {"val": 7_001, "test": 9_001}


def build(split: str, per_kind: int, n: int) -> dict:
    pools, seed = rule_splits(), EVAL_SEEDS[split]
    return {
        "iid": make_groups([seed, 10], n, 1, 1, pools["train"]),
        "menu": make_groups([seed, 11], n // 4, 8, 1, pools[split]),
        "quads": make_quads(seed, per_kind, pools[split]),
    }


@torch.no_grad()
def score(model: Predictor, g: Groups, target: np.ndarray, goal: np.ndarray, batch: int = 16384):
    """Predicted utility (n, A, R) and, for forward models, predicted final states (n, A, R, 4)."""
    dev = next(model.parameters()).device
    n, a, r = g.final.shape[:3]
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).long().to(dev)
    i, j, k = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(a), np.arange(r), indexing="ij"))
    us, ps = [], []
    for c in range(0, len(i), batch):
        ii, jj, kk = i[c:c + batch], j[c:c + batch], k[c:c + batch]
        tt, gg = t(target[ii]), t(goal[ii])
        with torch.autocast(dev.type, torch.bfloat16):
            out = model(t(g.state[ii]), t(g.rule[ii, kk]), t(g.prog[ii, jj]), tt, gg)
        if model.direct:
            us.append(out.float())
        else:
            us.append(expected_utility(out)[torch.arange(len(ii), device=dev), tt, gg])
            ps.append(out.argmax(-1))
    u = torch.cat(us).cpu().numpy().reshape(n, a, r)
    return u, torch.cat(ps).cpu().numpy().reshape(n, a, r, 4) if ps else None


def evaluate(model: Predictor, sets: dict, iid_only: bool = False) -> tuple[dict, dict]:
    model.eval()
    out: dict = {}
    zeros = lambda g: np.zeros(len(g), int)
    iid = sets["iid"]
    _, p = score(model, iid, zeros(iid), zeros(iid))
    out["iid_state_acc"] = None if p is None else float((p == iid.final).all(-1).mean())
    if iid_only:
        return out, {}

    menu, rng = sets["menu"], np.random.default_rng(5)
    n = len(menu)
    target, goal = rng.integers(0, 4, n), rng.integers(0, M, n)
    u, p = score(model, menu, target, goal)
    u = u[..., 0]
    true = -np.abs(menu.final[np.arange(n), :, 0, target].astype(int) - goal[:, None])
    d, dt = u[:, 0] - u[:, 1], true[:, 0] - true[:, 1]
    untied = dt != 0
    out["comp_state_acc"] = None if p is None else float((p == menu.final).all(-1).mean())
    out["comp_pair_acc"] = float((d * dt > 0)[untied].mean())
    pick = true[np.arange(n), u.argmax(1)]
    out["comp_regret"] = float((true.max(1) - pick).mean())
    out["comp_random_regret"] = float((true.max(1) - true.mean(1)).mean())

    q: Quads = sets["quads"]
    u, _ = score(model, q.groups, q.target, q.goal)
    side = (u[:, 0] - u[:, 1]) * q.gap > 0
    both, kind = side.all(1), q.groups.kind
    out["quad_both_by_kind"] = {k: float(both[kind == i].mean()) for i, k in enumerate(KINDS)}
    out["quad_both"] = float(both.mean())  # kinds are equally sized, so this is balanced
    out["quad_side_acc"] = float(side.mean())
    return out, {"both": both, "side": side, "kind": kind, "cluster": q.cluster}
