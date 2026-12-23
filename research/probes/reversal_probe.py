"""Feasibility probe: do single-clause rule edits reverse action preferences?

Not the RIFT-Bench oracle. A deliberately small DSL used to decide whether the
reversal-quad evaluation is viable before the benchmark is built.

State: four variables in Z_10. Program: straight-line `x := y OP z` statements.
Rule system: meaning of three operator symbols, a write mode, an execution order.
Intervention: one single-statement program edit. Utility: -|target - goal|.
"""
from __future__ import annotations

import argparse
import json
import random
from itertools import product

M, N_VARS, N_SYMS = 10, 4, 3
PRIMS = {
    "add": lambda a, b: (a + b) % M,
    "sub": lambda a, b: (a - b) % M,
    "mul": lambda a, b: (a * b) % M,
    "max": max,
    "min": min,
    "absdiff": lambda a, b: abs(a - b),
}
SRC = {
    "add": "(({a})+({b}))%10", "sub": "(({a})-({b}))%10", "mul": "(({a})*({b}))%10",
    "max": "({a} if {a}>{b} else {b})", "min": "({b} if {a}>{b} else {a})",
    "absdiff": "({a}-{b} if {a}>{b} else {b}-{a})",
}
WRITES, ORDERS = ("overwrite", "accumulate"), ("forward", "reverse")
ALL_RULES = [(ops, w, o) for ops in product(PRIMS, repeat=N_SYMS) for w in WRITES for o in ORDERS]


def run(rule, prog, state):
    """Reference interpreter."""
    ops, write, order = rule
    s = list(state)
    for x, y, op, z in (prog if order == "forward" else reversed(prog)):
        v = PRIMS[ops[op]](s[y], s[z])
        s[x] = v if write == "overwrite" else (s[x] + v) % M
    return tuple(s)


def run_compiled(rule, prog, state):
    """Independent check: compile to Python source and execute it."""
    ops, write, order = rule
    lines = [f"v{i}={v}" for i, v in enumerate(state)]
    for x, y, op, z in (list(prog) if order == "forward" else list(prog)[::-1]):
        e = SRC[ops[op]].format(a=f"v{y}", b=f"v{z}")
        lines.append(f"v{x}={e}" if write == "overwrite" else f"v{x}=(v{x}+({e}))%10")
    env: dict = {}
    exec("\n".join(lines), env)
    return tuple(env[f"v{i}"] for i in range(N_VARS))


def rand_stmt(rng):
    return (rng.randrange(N_VARS), rng.randrange(N_VARS), rng.randrange(N_SYMS), rng.randrange(N_VARS))


def edits(rng, prog, k):
    """k distinct single-statement edits: replace, delete, or swap with successor."""
    out = set()
    while len(out) < k:
        p, i = list(prog), rng.randrange(len(prog))
        kind = rng.choice(("replace", "replace", "delete", "swap"))
        if kind == "replace":
            p[i] = rand_stmt(rng)
        elif kind == "delete":
            del p[i]
        elif i + 1 < len(p):
            p[i], p[i + 1] = p[i + 1], p[i]
        if tuple(p) != tuple(prog):
            out.add(tuple(p))
    return sorted(out)


def edit_rule(rng, rule):
    """Change exactly one clause."""
    ops, w, o = rule
    kind = rng.choice(("operator", "operator", "operator", "write", "order"))
    if kind == "write":
        return kind, (ops, WRITES[1 - WRITES.index(w)], o)
    if kind == "order":
        return kind, (ops, w, ORDERS[1 - ORDERS.index(o)])
    i = rng.randrange(N_SYMS)
    new = rng.choice([p for p in PRIMS if p != ops[i]])
    return kind, (ops[:i] + (new,) + ops[i + 1:], w, o)


def sign(x):
    return (x > 0) - (x < 0)


def probe(n, length, k, seed):
    rng = random.Random(seed)
    c = dict.fromkeys(("untied", "rev", "blind_ok", "stale_ok", "rev_blind_ok", "rev_n",
                       "stale_exact", "exec", "stale_opt", "blind_opt"), 0.0)
    regret = {"stale": 0.0, "blind": 0.0, "random": 0.0}
    by_kind: dict = {}
    for _ in range(n):
        state = tuple(rng.randrange(M) for _ in range(N_VARS))
        prog = tuple(rand_stmt(rng) for _ in range(length))
        acts = edits(rng, prog, k)
        tgt, goal = rng.randrange(N_VARS), rng.randrange(M)
        r1 = rng.choice(ALL_RULES)
        kind, r2 = edit_rule(rng, r1)
        f1, f2 = ([run(r, a, state) for a in acts] for r in (r1, r2))
        for r, f in ((r1, f1), (r2, f2)):
            assert all(run_compiled(r, a, state) == x for a, x in zip(acts, f)), "interpreters disagree"
        u1, u2 = ([-abs(s[tgt] - goal) for s in f] for f in (f1, f2))
        # Best rule-blind scorer: true utility averaged over a fresh sample of rules.
        sample = rng.sample(ALL_RULES, 96)
        ub = [sum(-abs(run(r, a, state)[tgt] - goal) for r in sample) / 96 for a in acts]
        c["exec"] += k
        c["stale_exact"] += sum(x == y for x, y in zip(f1, f2))
        best = max(u2)
        for name, u in (("stale", u1), ("blind", ub)):
            pick = u2[max(range(k), key=u.__getitem__)]
            regret[name] += best - pick
            c[f"{name}_opt"] += pick == best
        regret["random"] += best - sum(u2) / k
        # One action pair per state keeps samples independent.
        i, j = rng.sample(range(k), 2)
        d1, d2, db = sign(u1[i] - u1[j]), sign(u2[i] - u2[j]), sign(ub[i] - ub[j])
        bk = by_kind.setdefault(kind, [0, 0])
        if d2:
            c["untied"] += 1
            c["blind_ok"] += 0.5 if db == 0 else db == d2
            c["stale_ok"] += 0.5 if d1 == 0 else d1 == d2
        if d1 and d2:
            bk[1] += 1
            if d1 == -d2:
                bk[0] += 1
                c["rev"] += 1
                # Both sides correct is impossible for a rule-blind scorer.
                c["rev_blind_ok"] += (db == d1) and (db == d2)
    both = sum(b for _, b in by_kind.values())
    return {
        "program_length": length, "n_states": n, "candidates": k, "seed": seed,
        "reversal_rate_among_untied_pairs": c["rev"] / both,
        "reversal_yield_per_state": c["rev"] / n,
        "reversal_rate_by_clause": {q: a / b for q, (a, b) in sorted(by_kind.items())},
        "stale_rule": {"exact_state_acc": c["stale_exact"] / c["exec"], "pair_acc": c["stale_ok"] / c["untied"],
                       "top1_optimal": c["stale_opt"] / n, "regret": regret["stale"] / n},
        "best_rule_blind": {"pair_acc": c["blind_ok"] / c["untied"], "top1_optimal": c["blind_opt"] / n,
                            "regret": regret["blind"] / n, "quad_both_correct": c["rev_blind_ok"] / max(c["rev"], 1)},
        "random_choice_regret": regret["random"] / n,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--length", type=int, default=4)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    # Golden cases, worked by hand.
    fwd = (("add", "sub", "mul"), "overwrite", "forward")
    p = ((0, 1, 0, 2), (3, 0, 2, 0))
    assert run(fwd, p, (0, 4, 9, 1)) == (3, 4, 9, 9)
    assert run((fwd[0], "overwrite", "reverse"), p, (0, 4, 9, 1)) == (3, 4, 9, 0)
    assert run((fwd[0], "accumulate", "forward"), p, (2, 4, 9, 1)) == (5, 4, 9, 6)
    print(json.dumps(probe(a.n, a.length, a.k, a.seed), indent=1))
