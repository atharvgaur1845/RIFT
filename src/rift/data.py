"""Splits, training groups and evaluation sets. Everything is seeded and deterministic."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .semantics import CLAUSE_SIZES, M, N_RULES, N_SYMS, N_VARS, clauses, execute, family_ids, rule_ids

SPLIT_SEED = 20261223
KINDS = ("operator", "write", "order")


def rule_splits() -> dict[str, np.ndarray]:
    """Family-level split of all rule systems: 70% train, 10% val, 20% test."""
    ids = np.arange(N_RULES)
    fam = family_ids(ids)
    fams = np.random.default_rng(SPLIT_SEED).permutation(np.unique(fam))
    a, b = round(0.7 * len(fams)), round(0.8 * len(fams))
    parts = {"train": fams[:a], "val": fams[a:b], "test": fams[b:]}
    return {k: ids[np.isin(fam, v)] for k, v in parts.items()}


@dataclass
class Groups:
    """n states, each crossed with A interventions and R rule systems."""

    state: np.ndarray  # (n, 4)
    prog: np.ndarray   # (n, A, L, 4), after the edit
    rule: np.ndarray   # (n, R, 5)
    final: np.ndarray  # (n, A, R, 4)
    kind: np.ndarray   # (n,) changed clause, index into KINDS; -1 if R == 1

    def __len__(self) -> int:
        return len(self.state)

    def take(self, i) -> "Groups":
        return Groups(*(getattr(self, f)[i] for f in ("state", "prog", "rule", "final", "kind")))

    def digest(self) -> str:
        h = hashlib.sha256()
        for f in ("state", "prog", "rule", "final"):
            h.update(getattr(self, f).tobytes())
        return h.hexdigest()[:16]

    def row_keys(self) -> set[bytes]:
        """Identity of every (state, program) pair, for leakage checks."""
        n, a = self.prog.shape[:2]
        flat = np.concatenate([np.repeat(self.state, a, 0), self.prog.reshape(n * a, -1)], 1)
        return {r.tobytes() for r in flat}


def _statements(rng, shape) -> np.ndarray:
    hi = np.array([N_VARS, N_VARS, N_SYMS, N_VARS])
    return rng.integers(0, hi, (*shape, 4)).astype(np.int8)


def _edit(rng, base: np.ndarray) -> np.ndarray:
    """One edit per program: replace (1/2), delete (1/4) or swap neighbours (1/4)."""
    n, length = base.shape[:2]
    out, row = base.copy(), np.arange(n)
    kind = rng.choice(3, n, p=[0.5, 0.25, 0.25])
    i = rng.integers(0, length, n)
    r = kind == 0
    out[row[r], i[r]] = _statements(rng, (r.sum(),))
    out[row[kind == 1], i[kind == 1]] = -1
    j = rng.integers(0, length - 1, n)
    w = kind == 2
    out[row[w], j[w]], out[row[w], j[w] + 1] = base[row[w], j[w] + 1], base[row[w], j[w]]
    return out


def _distinct_edits(rng, base: np.ndarray, a: int) -> np.ndarray:
    out = np.stack([_edit(rng, base) for _ in range(a)], 1)
    while True:
        allp = np.concatenate([base[:, None], out], 1)
        same = (allp[:, :, None] == allp[:, None]).all((-1, -2))
        bad = np.triu(same, 1).any((1, 2))
        if not bad.any():
            return out
        out[bad] = np.stack([_edit(rng, base[bad]) for _ in range(a)], 1)


def _neighbour(rng, rid: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Change one clause and stay inside the pool. Returns ids, kinds and an ok mask."""
    c = clauses(rid)
    out, kind = rid.copy(), np.full(len(rid), -1)
    todo = np.arange(len(rid))
    for _ in range(200):
        col = rng.choice(5, len(todo))
        new = c[todo].copy()
        size = CLAUSE_SIZES[col]
        k = np.arange(len(todo))
        new[k, col] = (new[k, col] + rng.integers(1, size)) % size
        nid = rule_ids(new)
        ok = allowed[nid]
        out[todo[ok]], kind[todo[ok]] = nid[ok], np.maximum(col[ok] - 2, 0)
        todo = todo[~ok]
        if not len(todo):
            break
    return out, kind, kind >= 0


def make_groups(seed, n: int, a: int, r: int, pool: np.ndarray, length: int = 4) -> Groups:
    if r not in (1, 2):
        raise ValueError("r must be 1 or 2")
    rng = np.random.default_rng(seed)
    state = rng.integers(0, M, (n, N_VARS)).astype(np.int8)
    prog = _distinct_edits(rng, _statements(rng, (n, length)), a)
    rid = rng.choice(pool, n)
    kind = np.full(n, -1)
    ids = rid[:, None]
    if r == 2:
        allowed = np.zeros(N_RULES, bool)
        allowed[pool] = True
        r2, kind, ok = _neighbour(rng, rid, allowed)
        ids = np.stack([rid, r2], 1)
        if not ok.all():  # rule systems with no neighbour in the pool
            state, prog, ids, kind = state[ok], prog[ok], ids[ok], kind[ok]
    rule = clauses(ids)
    n = len(state)
    final = np.empty((n, a, r, N_VARS), np.int8)
    for i in range(a):
        for j in range(r):
            final[:, i, j] = execute(rule[:, j], prog[:, i], state)
    return Groups(state, prog, rule, final, kind)


@dataclass
class Quads:
    groups: Groups      # A = 2, R = 2
    target: np.ndarray  # (n,)
    goal: np.ndarray    # (n,)
    gap: np.ndarray     # (n, 2) true preference gap under each rule system
    cluster: np.ndarray  # (n,) id of the first rule system


def make_quads(seed: int, per_kind: int, pool: np.ndarray, length: int = 4) -> Quads:
    """Strict reversals, balanced over the kind of clause that changed."""
    parts, need, chunk = [], dict.fromkeys(range(3), per_kind), 0
    while any(need.values()):
        if chunk > 200:
            raise RuntimeError(f"could not find enough reversals, still missing {need}")
        g = make_groups([seed, chunk], 100_000, 2, 2, pool, length)
        rng = np.random.default_rng([seed, chunk, 1])
        n = len(g)
        target, goal = rng.integers(0, N_VARS, n), rng.integers(0, M, n)
        v = g.final[np.arange(n), :, :, target].astype(int)
        u = -np.abs(v - goal[:, None, None])
        gap = u[:, 0] - u[:, 1]
        rev = gap[:, 0] * gap[:, 1] < 0
        absent = [KINDS[k] for k, v in need.items() if v and not (g.kind == k).any()]
        if absent:
            raise RuntimeError(f"the rule pool has no pairs that differ in: {absent}")
        for k in need:
            i = np.flatnonzero(rev & (g.kind == k))[: need[k]]
            need[k] -= len(i)
            parts.append((g.take(i), target[i], goal[i], gap[i]))
        chunk += 1
    gs = [p[0] for p in parts]
    g = Groups(*(np.concatenate([getattr(x, f) for x in gs]) for f in ("state", "prog", "rule", "final", "kind")))
    t, go, ga = (np.concatenate([p[i] for p in parts]) for i in (1, 2, 3))
    return Quads(g, t, go, ga, rule_ids(g.rule[:, 0]))
