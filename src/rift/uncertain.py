"""Choices under partly known rules, with exact references (research/UNCERTAIN_RULES.md).

The meaning of each operator symbol is hidden. The item shows a few examples (a, b, result) per symbol. The library of
possible operators is known and every operator is equally likely, so the exact posterior is uniform over the rule sets
that agree with the examples. Items may be selected ONLY by what the solver can see: a filter that looks at `truth`
would make this posterior wrong.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

M, V, S, C, MAX_EX = 10, 8, 4, 4, 4  # values, variables, symbols, candidates, most examples per symbol
_a, _b = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
LIBRARY = {
    "add": _a + _b, "sub": _a - _b, "mul": _a * _b, "max": np.maximum(_a, _b), "min": np.minimum(_a, _b), "absdiff": abs(_a - _b),
    "rsub": _b - _a, "add2b": _a + 2 * _b, "2a_add": 2 * _a + _b, "mul_a": _a * _b + _a, "add_sq": _a + _b * _b, "near": 9 - abs(_a - _b),
}
TABLE = np.stack([t % M for t in LIBRARY.values()]).astype(np.int8)
K = len(TABLE)
MAX_SETS = 1024  # items with more consistent rule sets are left out; this depends on the examples only
MIN_GAP = 0.05   # best minus worst candidate, in expected utility under the posterior
LENGTHS, EXAMPLES = (4, 8, 16, 32), (1, 2, 4)
EVAL_SEEDS = {"val": 61_001, "test": 62_001}  # the test split is not opened before a confirmatory run


@dataclass
class Items:
    state: np.ndarray   # (n, V)
    prog: np.ndarray    # (n, L, 4) statements [dst, src1, symbol, src2]; the one at k is replaced by a candidate
    k: np.ndarray       # (n,)
    cand: np.ndarray    # (n, C, 4), all with the same dst
    write: np.ndarray   # (n,) 0 overwrite, 1 accumulate; given to the solver
    ex: np.ndarray      # (n, S, MAX_EX, 3) examples a, b, result; -1 where absent
    target: np.ndarray  # (n,)
    goal: np.ndarray    # (n,)
    delay: np.ndarray   # (n,) steps from k until the target can first depend on the choice
    truth: np.ndarray   # (n, S) hidden operators, for scoring only

    def __len__(self) -> int:
        return len(self.state)

    def take(self, i) -> "Items":
        return Items(*(getattr(self, f.name)[i] for f in fields(self)))

    def branches(self) -> np.ndarray:
        """(n, C, L, 4) the full program of every candidate."""
        p = np.repeat(self.prog[:, None], C, 1)
        p[np.arange(len(self)), :, self.k] = self.cand
        return p

    def digest(self) -> str:
        return hashlib.sha256(b"".join(getattr(self, f.name).tobytes() for f in fields(self))).hexdigest()[:16]


def concat(parts: list[Items]) -> Items:
    return Items(*(np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Items)))


def execute(ops: np.ndarray, write: np.ndarray, prog: np.ndarray, state: np.ndarray, stop: np.ndarray | None = None) -> np.ndarray:
    """Final states (N, V). ops (N, S) or, to change the rules at every step, (N, L, S). Steps after `stop` are skipped."""
    s, row = state.copy(), np.arange(len(state))
    for t in range(prog.shape[1]):
        d, y, sym, z = prog[:, t].T
        v = TABLE[(ops if ops.ndim == 2 else ops[:, t])[row, sym], s[row, y], s[row, z]]
        v = np.where(write == 1, (s[row, d] + v) % M, v)
        s[row, d] = v if stop is None else np.where(t <= stop, v, s[row, d])
    return s


def consistent(ex: np.ndarray) -> np.ndarray:
    """(n, S, K) operators that agree with every example of the symbol."""
    a, b, r = np.moveaxis(ex, -1, 0)
    return ((TABLE[:, a, b] == r) | (a < 0)).all(-1).transpose(1, 2, 0)


def rule_sets(ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every consistent rule set of every item: item index (H,) and operators (H, S)."""
    who, ops = [], []
    for i, o in enumerate(ok):
        g = np.stack(np.meshgrid(*(np.flatnonzero(x) for x in o), indexing="ij"), -1).reshape(-1, S)
        who.append(np.full(len(g), i)); ops.append(g)
    return np.concatenate(who), np.concatenate(ops)


def utility(value: np.ndarray, goal: np.ndarray) -> np.ndarray:
    return -np.abs(value.astype(int) - goal) / (M - 1)


def average(it: Items, who: np.ndarray, ops: np.ndarray, stop: np.ndarray | None = None) -> np.ndarray:
    """(n, C) mean utility of every candidate over the given (item, rules) rows."""
    br, out, count = it.branches(), np.empty((len(it), C)), np.bincount(who, minlength=len(it))
    for c in range(C):
        end = execute(ops, it.write[who], br[who, c], it.state[who], None if stop is None else stop[who])
        out[:, c] = np.bincount(who, utility(end[np.arange(len(who)), it.target[who]], it.goal[who]), len(it)) / count
    return out


def exact(it: Items) -> np.ndarray:
    return average(it, *rule_sets(consistent(it.ex)))


def _draw(rng, n: int, length: int, examples: int) -> Items:
    truth = rng.integers(0, K, (n, S))
    ex = np.full((n, S, MAX_EX, 3), -1, np.int8)
    ab = rng.integers(0, M, (n, S, examples, 2))
    ex[:, :, :examples, :2] = ab
    ex[:, :, :examples, 2] = TABLE[truth[..., None], ab[..., 0], ab[..., 1]]
    prog = rng.integers(0, [V, V, S, V], (n, length, 4)).astype(np.int8)
    k, write, row = rng.integers(0, length, n), rng.integers(0, 2, n), np.arange(n)
    code = rng.random((n, V * S * V)).argpartition(C, 1)[:, :C]  # distinct (src1, symbol, src2)
    y, sym, z = np.unravel_index(code, (V, S, V))
    dst = prog[row, k, 0]
    cand = np.stack([np.repeat(dst[:, None], C, 1), y, sym, z], -1).astype(np.int8)
    # Which variables can depend on the choice, from the program text alone.
    hit, first = np.zeros((n, V), bool), np.full((n, V), -1)
    for t in range(length):
        d, a, _, b = prog[:, t].T
        now = np.where(t == k, True, hit[row, a] | hit[row, b] | ((write == 1) & hit[row, d]))
        hit[row, d] = now
        new = now & (first[row, d] < 0)
        first[row[new], d[new]] = (t - k)[new]
    target = np.where(hit, rng.random((n, V)), -1).argmax(1)
    it = Items(rng.integers(0, M, (n, V)).astype(np.int8), prog, k, cand, write, ex, target, rng.integers(0, M, n), first[row, target], truth)
    return it.take(hit.any(1))


def make_items(seed, n: int, length: int, examples: int) -> tuple[Items, np.ndarray]:
    """n items on which the choice matters, and the exact expected utility of their candidates."""
    if not 1 <= examples <= MAX_EX:
        raise ValueError("examples")
    parts, eu, have = [], [], 0
    for chunk in range(1000):
        it = _draw(np.random.default_rng([seed, length, examples, chunk]), 1000, length, examples)
        it = it.take(consistent(it.ex).sum(-1).prod(-1) <= MAX_SETS)
        u = exact(it)
        keep = np.ptp(u, axis=1) >= MIN_GAP
        parts.append(it.take(keep)); eu.append(u[keep]); have += keep.sum()
        if have >= n:
            return concat(parts).take(slice(n)), np.concatenate(eu)[:n]
    raise RuntimeError("could not find enough items")


# --- Solvers that need no training. Each returns a score per candidate (n, C). ---

def _pick(rng, ok: np.ndarray, extra: tuple) -> np.ndarray:
    """Independent uniform draws of a consistent operator per symbol: (n, *extra, S)."""
    p = rng.random((len(ok), *extra, S, K))
    return np.where(ok.reshape(len(ok), *(1,) * len(extra), S, K), p, -1).argmax(-1)


def sampled(it: Items, rng, draws: int, per_step: bool = False, evidence: bool = True) -> np.ndarray:
    """Monte Carlo rollouts. per_step: the operators are drawn again at every step, so the rollout forgets what it assumed."""
    ok = consistent(it.ex) if evidence else np.ones((len(it), S, K), bool)
    total = np.zeros((len(it), C))
    for _ in range(draws):
        ops = _pick(rng, ok, (it.prog.shape[1],) if per_step else ())
        total += average(it, np.arange(len(it)), ops)
    return total / draws


def likeliest(it: Items) -> np.ndarray:
    """Feeds back only the most likely next value: the best a network that carries its decoded state can do."""
    ok, br, row, out = consistent(it.ex), it.branches(), np.arange(len(it)), np.empty((len(it), C))
    for c in range(C):
        s = it.state.copy()
        for t in range(it.prog.shape[1]):
            d, y, sym, z = br[:, c, t].T
            v = TABLE[:, s[row, y], s[row, z]].T  # (n, K)
            votes = ((v[..., None] == np.arange(M)) & ok[row, sym][..., None]).sum(1)
            v = votes.argmax(-1)
            s[row, d] = np.where(it.write == 1, (s[row, d] + v) % M, v)
        out[:, c] = utility(s[row, it.target], it.goal)
    return out


def marginals(it: Items) -> np.ndarray:
    """Carries a separate distribution per variable: uncertainty is kept, but every link between variables and steps is lost."""
    ok, br, row, out, eye = consistent(it.ex), it.branches(), np.arange(len(it)), np.empty((len(it), C)), np.eye(M)
    w = ok / ok.sum(-1, keepdims=True)
    hot = eye[TABLE]  # (K, a, b, value)
    shift = eye[(_a + _b) % M]  # (old, value, new)
    for c in range(C):
        p = eye[it.state]
        for t in range(it.prog.shape[1]):
            d, y, sym, z = br[:, c, t].T
            f = np.tensordot(w[row, sym], hot, 1)  # (n, a, b, value)
            pd = p[row, d]
            # Within one step, a variable that is read twice counts as one variable.
            two = np.where((y == z)[:, None, None], p[row, y][:, :, None] * eye, p[row, y][:, :, None] * p[row, z][:, None])
            new = np.einsum("nab,nabv->nv", two, f)
            acc = it.write == 1
            if acc.any():
                q = np.einsum("no,nv,ovw->nw", pd[acc], new[acc], shift)
                for own_y in (True, False):
                    i = acc & ((y == d) if own_y else ((z == d) & (y != d)))
                    if i.any():
                        other, same = (z, y) if own_y else (y, z)
                        both = (other == same)[i][:, None, None]
                        po = np.where(both, eye, p[row, other][i][:, None])  # (m, old, other)
                        g = f[i] if own_y else f[i].transpose(0, 2, 1, 3)
                        q[i[acc]] = np.einsum("no,nob,nobv,ovw->nw", pd[i], po, g, shift, optimize=True)
                new[acc] = q
            p[row, d] = new
        out[:, c] = (p[row, it.target] * utility(np.arange(M), it.goal[:, None])).sum(-1)
    return out


def solvers(it: Items, eu: np.ndarray, seed: int, draws: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng([seed, 99])
    return {
        "exact": eu,
        "exact_sampled": sampled(it, rng, draws),
        "one_guess": sampled(it, rng, 1),
        "likeliest_state": likeliest(it),
        "separate_variables": marginals(it),
        "forgets_rules": sampled(it, rng, draws, per_step=True),
        "ignores_examples": sampled(it, rng, draws, evidence=False),
        "short_sighted": average(it, *rule_sets(consistent(it.ex)), stop=it.k),
        "random": np.zeros_like(eu),
    }


def excess_regret(score: np.ndarray, eu: np.ndarray) -> np.ndarray:
    """Expected utility lost against the best choice possible with this evidence. Ties are broken at random, in expectation."""
    best = score >= score.max(1, keepdims=True) - 1e-9
    return eu.max(1) - (eu * best).sum(1) / best.sum(1)


def report(seed: int, n: int, draws: int, length: int, examples: int) -> dict:
    it, eu = make_items(seed, n, length, examples)
    ex = {k: excess_regret(v, eu) for k, v in solvers(it, eu, seed, draws).items()}
    base, boot = ex["random"], np.random.default_rng(0).integers(0, n, (1000, n))
    lost = {}
    for k, v in ex.items():
        r = v[boot].mean(1) / base[boot].mean(1)
        lost[k] = [round(100 * float(x), 1) for x in (v.mean() / base.mean(), *np.quantile(r, [0.025, 0.975]))]
    u = average(it, np.arange(n), it.truth)
    hindsight = u.max(1) - np.take_along_axis(u, eu.argmax(1)[:, None], 1)[:, 0]
    late = it.delay >= 4
    return {"length": length, "examples": examples, "n": n, "digest": it.digest(),
            "rule_sets_median": float(np.median(consistent(it.ex).sum(-1).prod(-1))),
            "one_rule_set": round(float((consistent(it.ex).sum(-1).prod(-1) == 1).mean()), 3),
            "random_excess_regret": round(float(base.mean()), 4), "exact_regret_in_hindsight": round(float(hindsight.mean()), 4),
            "percent_of_random_regret": lost, "n_delay_4_or_more": int(late.sum()),
            "percent_at_delay_4_or_more": {k: round(100 * float(v[late].mean() / base[late].mean()), 1) for k, v in ex.items()} if late.sum() >= 50 else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, choices=LENGTHS, required=True)
    ap.add_argument("--examples", type=int, choices=EXAMPLES, required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=256)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r = report(EVAL_SEEDS["val"], a.n, a.draws, a.length, a.examples)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"L{a.length}-E{a.examples}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r))


if __name__ == "__main__":
    main()
