"""Exploratory audit of the falsification data and of what the trained forward models get wrong. No training.

python research/probes/audit_e1.py data|errors [--runs GLOB] --out FILE
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from rift.data import KINDS, make_groups, make_quads, rule_splits
from rift.evaluate import EVAL_SEEDS, score
from rift.semantics import M, N_VARS, PRIMS, TABLE, clauses, execute, family_ids

AUDIT_SEED = 31_001  # not used by training, tuning or the confirmatory evaluation


def run_steps(rule, prog, state, *, op=None, wr=None, seq=None, src=None, skip=None, initial=None, value=None):
    """Oracle with optional faults at single executed steps. Returns final states, step values and dependency depth."""
    n, length = prog.shape[:2]
    row, s, depth = np.arange(n), state.astype(int).copy(), np.zeros((n, N_VARS), int)
    if seq is None:
        seq = np.where(rule[:, 4:5] == 0, np.arange(length), np.arange(length)[::-1])
    vals = np.zeros((n, length), int)
    for t in range(length):
        dst, y, sym, z = prog[row, seq[:, t]].astype(int).T
        live = dst >= 0
        o, w = rule[row, sym].astype(int), rule[:, 3].astype(int)
        if op and op[0] == t:
            o = (o + op[1]) % len(PRIMS)
        if wr == t:
            w = 1 - w
        if src and src[0] == t:
            y, z = ((y + src[2]) % N_VARS, z) if src[1] == 0 else (y, (z + src[2]) % N_VARS)
        if skip == t:
            live = np.zeros(n, bool)
        read = state.astype(int) if initial == t else s
        v = TABLE[o, read[row, y], read[row, z]].astype(int)
        v = np.where(w == 1, (s[row, dst] + v) % M, v)
        if value and value[0] == t:
            v = (v + value[1]) % M
        d = 1 + np.maximum(np.maximum(depth[row, y], depth[row, z]), np.where(w == 1, depth[row, dst], 0))
        s[row[live], dst[live]], depth[row[live], dst[live]] = v[live], d[live]
        vals[:, t] = v
    return s, vals, depth


def faults(rule, prog, state):
    """Final states under every single fault: name -> (alternatives, n, 4)."""
    length = prog.shape[1]
    f = lambda **k: run_steps(rule, prog, state, **k)[0]
    base = np.where(rule[:, 4:5] == 0, np.arange(length), np.arange(length)[::-1])

    def swapped(t):
        q = base.copy()
        q[:, [t, t + 1]] = q[:, [t + 1, t]]
        return q

    def rules(col, k, size):
        r = rule.copy()
        r[:, col] = (r[:, col] + k) % size
        return r

    ex = lambda r: execute(r, prog, state).astype(int)
    return {k: np.stack(v) for k, v in {
        "rule: operator misread everywhere": [ex(rules(c, k, 6)) for c in range(3) for k in range(1, 6)],
        "rule: write mode flipped everywhere": [ex(rules(3, 1, 2))],
        "rule: order flipped": [ex(rules(4, 1, 2))],
        "step: wrong operator": [f(op=(t, k)) for t in range(length) for k in range(1, 6)],
        "step: wrong write mode": [f(wr=t) for t in range(length)],
        "step: wrong source variable": [f(src=(t, a, k)) for t in range(length) for a in (0, 1) for k in (1, 2, 3)],
        "step: skipped": [f(skip=t) for t in range(length)],
        "step: read initial instead of current values": [f(initial=t) for t in range(1, length)],
        "step: neighbours executed in wrong order": [f(seq=swapped(t)) for t in range(length - 1)],
        "any single wrong step value": [f(value=(t, k)) for t in range(length) for k in range(1, 10)],
    }.items()}


def share(c: Counter) -> dict:
    n = sum(c.values())
    return {k: [v, round(v / n, 4)] for k, v in c.most_common()}


def swap_names(r1, r2):
    """Unordered and ordered name of the changed clause, plus its position."""
    col = (r1 != r2).argmax(1)
    row = np.arange(len(r1))
    a, b = r1[row, col], r2[row, col]
    names = {3: ("overwrite", "accumulate"), 4: ("forward", "reverse")}
    nm = [names.get(c, PRIMS) for c in col]
    return ([" / ".join(sorted((m[x], m[y]))) for m, x, y in zip(nm, a, b)],
            [f"{m[x]} -> {m[y]}" for m, x, y in zip(nm, a, b)], col)


def audit_data() -> dict:
    pools, out = rule_splits(), {}
    q = make_quads(EVAL_SEEDS["test"], 2000, pools["test"])  # the confirmatory quads
    g = q.groups
    swap, direction, col = swap_names(g.rule[:, 0], g.rule[:, 1])
    fam = family_ids(q.cluster)
    out["quads"] = {
        "n": len(g), "swaps": share(Counter(swap)), "directions": share(Counter(direction)),
        "symbol_position": share(Counter(int(c) for c in col[col < 3])),
        "duplicates": len(g) - len({x.tobytes() for x in np.concatenate(
            [g.state, g.prog.reshape(len(g), -1), g.rule.reshape(len(g), -1)], 1)}),
        "families_in_split": len(np.unique(family_ids(pools["test"]))),
        "by_kind": {KINDS[k]: {
            "rule_systems": len(np.unique(q.cluster[g.kind == k])), "families": len(np.unique(fam[g.kind == k])),
            "largest_family_share": float(np.unique(fam[g.kind == k], return_counts=True)[1].max() / (g.kind == k).sum()),
        } for k in range(3)},
        "target": share(Counter(q.target.tolist())), "goal": share(Counter(q.goal.tolist())),
        "true_gap_abs": share(Counter(np.abs(q.gap).ravel().tolist())),
    }
    for split in ("train", "test"):
        w = make_groups([AUDIT_SEED, 1], 300_000, 2, 2, pools[split])
        rng = np.random.default_rng(AUDIT_SEED)
        t, go = rng.integers(0, 4, len(w)), rng.integers(0, M, len(w))
        u = -np.abs(w.final[np.arange(len(w)), :, :, t].astype(int) - go[:, None, None])
        gap = u[:, 0] - u[:, 1]
        rev, untied = gap[:, 0] * gap[:, 1] < 0, (gap != 0).all(1)
        sw = np.array(swap_names(w.rule[:, 0], w.rule[:, 1])[0])
        prims = clauses(pools[split])[:, :3]
        out[split] = {
            "rule_systems": len(pools[split]), "families": len(np.unique(family_ids(pools[split]))),
            "primitive_share": {p: round(float((prims == i).mean()), 4) for i, p in enumerate(PRIMS)},
            "natural_kind_share": {k: round(float((w.kind == i).mean()), 4) for i, k in enumerate(KINDS)},
            "swaps": {s: {"share": round(float((sw == s).mean()), 4), "reversal_of_untied": round(float(rev[(sw == s) & untied].mean()), 4)}
                      for s in np.unique(sw)},
            "missing_operator_swaps": [f"{a} / {b}" for i, a in enumerate(sorted(PRIMS)) for b in sorted(PRIMS)[i + 1:]
                                       if f"{a} / {b}" not in set(sw)],
        }
    return out


def load(path: Path):
    import torch
    from rift.model import Predictor
    cfg = json.loads((path / "result.json").read_text())["config"]
    model = Predictor(cfg["d"], cfg["layers"], mask_rules=cfg["arm"] == "E0", direct=False).cuda().eval()
    model.load_state_dict(torch.load(path / "model.pt", weights_only=True))
    return model


def predict(models, g):
    z = np.zeros(len(g), int)
    return np.stack([score(m, g, z, z)[1][:, 0, 0] for m in models])  # (seeds, n, 4)


def by(ok: np.ndarray, key: np.ndarray, names=None) -> dict:
    """Mean and seed SD of accuracy in each group. ok: (seeds, n)."""
    res = {}
    for k in np.unique(key):
        m = key == k
        x = ok[:, m].mean(1)
        res[str(names[k] if names else k)] = {"acc": round(float(x.mean()), 4), "seed_sd": round(float(x.std(ddof=1)), 4) if len(x) > 1 else None, "n": int(m.sum())}
    return res


def audit_errors(runs: list[Path]) -> dict:
    models, pools = [load(r) for r in runs], rule_splits()
    g = make_groups([AUDIT_SEED, 2], 40_000, 1, 1, pools["test"])
    rule, prog, true = g.rule[:, 0], g.prog[:, 0], g.final[:, 0, 0].astype(int)
    pred = predict(models, g)
    right = pred == true
    ok = right.all(-1)
    clean, _, depth = run_steps(rule, prog, g.state)
    assert (clean == true).all(), "step executor disagrees with the oracle"
    live = (prog[..., 0] >= 0).sum(1)
    out = {"runs": [str(r) for r in runs], "n": len(g), "state_acc": by(ok, np.zeros(len(g), int)),
           "by_statements": by(ok, live), "by_max_depth": by(ok, depth.max(1)),
           "by_write": by(ok, rule[:, 3], ("overwrite", "accumulate")), "by_order": by(ok, rule[:, 4], ("forward", "reverse")),
           "variable_acc_by_depth": by(right.reshape(len(models), -1), depth.ravel()),
           "variable_acc_by_depth_overwrite": by(right[:, rule[:, 3] == 0].reshape(len(models), -1), depth[rule[:, 3] == 0].ravel()),
           "variable_acc_by_depth_accumulate": by(right[:, rule[:, 3] == 1].reshape(len(models), -1), depth[rule[:, 3] == 1].ravel())}

    # One operator at a time: single-statement programs are out of distribution, so use operator counts instead.
    row = np.arange(len(g))[:, None]
    used = np.where(prog[..., 0] >= 0, rule[row, prog[..., 2]], -1)
    X = np.stack([(used == i).sum(1) for i in range(len(PRIMS))] + [np.ones(len(g))], 1).astype(float)
    coef = np.stack([np.linalg.lstsq(X[live == 4][:, :-1], 1.0 - ok[s][live == 4], rcond=None)[0] for s in range(len(models))])
    out["added_error_per_use_4_statements"] = {p: [round(float(coef[:, i].mean()), 4), round(float(coef[:, i].std(ddof=1)), 4) if len(coef) > 1 else None]
                                               for i, p in enumerate(PRIMS)}

    wrong = (~right).sum(-1)
    out["wrong_variables_given_error"] = share(Counter(wrong[wrong > 0].tolist()))
    p = (~ok).mean(1)
    rng = np.random.default_rng(0)
    if len(models) > 1:
        out["wrong_in_all_seeds"] = {"observed": float((~ok).all(0).mean()), "if_independent": float(p.prod())}
    dist = np.minimum((pred - true) % M, (true - pred) % M)
    out["circular_distance_of_wrong_values"] = share(Counter(dist[~right].tolist()))

    out["parity_correct_given_wrong_value_by_depth"] = {
        str(d): [round(float((dist[:, depth == d][~right[:, depth == d]] % 2 == 0).mean()), 4), int((~right[:, depth == d]).sum())]
        for d in range(1, 5) if (~right[:, depth == d]).any()}
    iid = make_groups([AUDIT_SEED, 3], 40_000, 1, 1, pools["train"])
    di = run_steps(iid.rule[:, 0], iid.prog[:, 0], iid.state)[2].max(1)
    out["seen_rules_by_max_depth"] = by((predict(models, iid) == iid.final[:, 0, 0]).all(-1), di)

    # Which single faults reproduce the wrong answer? Reference: wrong values in the same variables, with
    # offsets drawn from the model's own error offsets (they are mostly even, so uniform offsets are too easy to beat).
    alt, hit, null = faults(rule, prog, g.state), {}, {}
    fake = np.where(right, true, (true + rng.choice(((pred - true) % M)[~right], pred.shape)) % M)
    for name, a in alt.items():
        real, chance = [], []
        for s in range(len(models)):
            e = ~ok[s]
            real.append((a[:, e] == pred[s][e]).all(-1).any(0))
            chance.append((a[:, e] == fake[s][e]).all(-1).any(0))
        hit[name], null[name] = np.concatenate(real), np.concatenate(chance)
    out["fault_match"] = {k: {"observed": round(float(hit[k].mean()), 4), "reference": round(float(null[k].mean()), 4)} for k in alt}
    named = [k for k in alt if k != "any single wrong step value"]
    H = np.stack([hit[k] for k in named])
    out["errors_matching_no_named_fault"] = round(float((~H.any(0)).mean()), 4)
    out["errors_matching_no_named_fault_reference"] = round(float((~np.stack([null[k] for k in named]).any(0)).mean()), 4)
    out["errors"] = int(H.shape[1])

    q = make_quads(EVAL_SEEDS["test"], 2000, pools["test"])
    u = np.stack([score(m, q.groups, q.target, q.goal)[0] for m in models])
    both = ((u[:, :, 0] - u[:, :, 1]) * q.gap > 0).all(-1)
    row = np.arange(len(q.groups))
    deep = np.stack([run_steps(q.groups.rule[:, j], q.groups.prog[:, i], q.groups.state)[2][row, q.target]
                     for i in (0, 1) for j in (0, 1)]).max(0)  # longest dependency chain behind any of the four outcomes
    swap, direction, _ = swap_names(q.groups.rule[:, 0], q.groups.rule[:, 1])
    out["quads"] = {"both": by(both, q.groups.kind, KINDS), "by_swap": by(both, np.array(swap)), "by_direction": by(both, np.array(direction)),
                    "by_deepest_target": by(both, deep), "by_deepest_target_write_kind_only": by(both[:, q.groups.kind == 1], deep[q.groups.kind == 1]),
                    "by_smallest_true_gap": by(both, np.abs(q.gap).min(1))}
    fam = by(both, family_ids(q.cluster))
    names = {f: "+".join(sorted(PRIMS[i] for i in clauses(np.array([int(f)]))[0, :3])) for f in fam}
    out["quads"]["by_family"] = {names[f]: v for f, v in sorted(fam.items(), key=lambda kv: kv[1]["acc"])}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("data", "errors"))
    ap.add_argument("--runs", default="experiments/results/main/E1-s*", help="glob of finished forward-model runs")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = audit_data() if a.part == "data" else audit_errors(sorted(Path().glob(a.runs)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
