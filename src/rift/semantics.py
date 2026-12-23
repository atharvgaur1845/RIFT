"""Rule systems and the vectorised oracle for the prototype DSL.

Rule clauses are an int array [op0, op1, op2, write, order]:
  op*   index into PRIMS, the meaning of operator symbol 0, 1 or 2
  write 0 = overwrite, 1 = accumulate
  order 0 = forward, 1 = reverse
A statement is [dst, src1, symbol, src2]; dst = -1 marks a deleted statement.
"""
from __future__ import annotations

import numpy as np

M, N_VARS, N_SYMS = 10, 4, 3
PRIMS = ("add", "sub", "mul", "max", "min", "absdiff")
CLAUSE_SIZES = np.array([6, 6, 6, 2, 2])
N_RULES = int(CLAUSE_SIZES.prod())

_a, _b = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
TABLE = np.stack([(_a + _b) % M, (_a - _b) % M, (_a * _b) % M, np.maximum(_a, _b),
                  np.minimum(_a, _b), np.abs(_a - _b)]).astype(np.int8)


def clauses(rule_id: np.ndarray) -> np.ndarray:
    return np.stack(np.unravel_index(rule_id, CLAUSE_SIZES), -1).astype(np.int8)


def rule_ids(c: np.ndarray) -> np.ndarray:
    return np.ravel_multi_index(np.moveaxis(c.astype(np.int64), -1, 0), CLAUSE_SIZES)


def family_ids(rule_id: np.ndarray) -> np.ndarray:
    """A family is an unordered set of operator meanings (with repeats).

    Relabelled symbols, both write modes and both orders stay in one family, so
    holding a family out leaves no near-copy of it in training.
    """
    c = clauses(rule_id)
    c[..., :3] = np.sort(c[..., :3], -1)
    c[..., 3:] = 0
    return rule_ids(c)


def execute(rule: np.ndarray, prog: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Final states. rule (N,5), prog (N,L,4), state (N,4) -> (N,4)."""
    s, n, length = state.astype(np.int8).copy(), len(state), prog.shape[1]
    row = np.arange(n)
    for t in range(length):
        pos = np.where(rule[:, 4] == 0, t, length - 1 - t)
        dst, y, sym, z = prog[row, pos].T
        live = dst >= 0
        v = TABLE[rule[row, sym], s[row, y], s[row, z]]
        v = np.where(rule[:, 3] == 1, (s[row, dst] + v) % M, v)
        s[row[live], dst[live]] = v[live]
    return s
