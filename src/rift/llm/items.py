"""Build diagnostic items and render them as prompts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..data import KINDS, _distinct_edits, _statements
from ..semantics import CLAUSE_SIZES, M, N_VARS, PRIMS, execute

STANDARD = np.array([0, 1, 2, 0, 0], np.int8)  # add, sub, mul, overwrite, forward
VARS = "abcd"
SYMBOLS = {"familiar": "+-*", "novel": "⊕⊗⊙"}
MEANING = {
    "add": "the sum of x and y, modulo 10",
    "sub": "x minus y, modulo 10 (so 2 minus 5 gives 7)",
    "mul": "the product of x and y, modulo 10",
    "max": "the larger of x and y",
    "min": "the smaller of x and y",
    "absdiff": "the absolute difference between x and y",
}


def _alter(rng, kind: np.ndarray) -> np.ndarray:
    """Standard rules with one clause changed."""
    n = len(kind)
    c = np.repeat(STANDARD[None], n, 0)
    col = np.where(kind == 0, rng.integers(0, 3, n), kind + 2)
    size = CLAUSE_SIZES[col]
    c[np.arange(n), col] = (c[np.arange(n), col] + rng.integers(1, size)) % size
    return c


def make_items(seed: int, per_cell: int, lengths=(2, 4)) -> list[dict]:
    """per_cell items for every (length, clause kind, reversal/stable) cell."""
    items = []
    for length in lengths:
        need = {(k, t): per_cell for k in range(3) for t in ("reversal", "stable")}
        for chunk in range(100):
            if not any(need.values()):
                break
            rng = np.random.default_rng([seed, length, chunk])
            n = 20_000
            row = np.arange(n)
            state = rng.integers(0, M, (n, N_VARS)).astype(np.int8)
            prog = _distinct_edits(rng, _statements(rng, (n, length)), 2)
            kind = rng.integers(0, 3, n)
            alt = _alter(rng, kind)
            target, goal = rng.integers(0, N_VARS, n), rng.integers(0, M, n)
            rules = (np.repeat(STANDARD[None], n, 0), alt)
            # value[i, side, program]
            value = np.stack([np.stack([execute(r, prog[:, a], state)[row, target] for a in range(2)], 1) for r in rules], 1).astype(int)
            u = -np.abs(value - goal[:, None, None])
            gap = u[..., 0] - u[..., 1]
            kinds = {"reversal": gap[:, 0] * gap[:, 1] < 0,
                     "stable": (gap[:, 0] * gap[:, 1] > 0) & (value[:, 0] != value[:, 1]).any(1)}
            for (k, t), left in need.items():
                for i in np.flatnonzero(kinds[t] & (kind == k))[:left]:
                    need[k, t] -= 1
                    # Alternate which label is right under standard rules.
                    flip = (gap[i, 0] > 0) != (need[k, t] % 2 == 0)
                    o = [1, 0] if flip else [0, 1]
                    items.append({
                        "id": f"L{length}-{KINDS[k]}-{t}-{per_cell - need[k, t] - 1:04d}",
                        "length": length, "kind": KINDS[k], "type": t,
                        "state": state[i].tolist(), "programs": prog[i][o].tolist(),
                        "target": int(target[i]), "goal": int(goal[i]),
                        "rules": {"standard": STANDARD.tolist(), "altered": alt[i].tolist()},
                        "values": {s: value[i, j][o].tolist() for j, s in enumerate(("standard", "altered"))},
                        "answer": {s: "AB"[int(gap[i, j] * (-1 if flip else 1) < 0)] for j, s in enumerate(("standard", "altered"))},
                    })
        if any(need.values()):
            raise RuntimeError(f"could not fill {need}")
    return items


def rule_text(rule: list[int], surface: str) -> str:
    sym = SYMBOLS[surface]
    lines = ["Every value is a single digit from 0 to 9."]
    lines += [f"`x {s} y` means {MEANING[PRIMS[p]]}." for s, p in zip(sym, rule[:3])]
    lines.append("`v = e` replaces the value of v with the value of e." if rule[3] == 0 else
                 "`v = e` adds the value of e to the current value of v, modulo 10, and stores the result in v.")
    lines.append("Statements run from the top line to the bottom line." if rule[4] == 0 else
                 "Statements run from the bottom line to the top line.")
    return "\n".join(f"{i}. {t}" for i, t in enumerate(lines, 1))


def program_text(prog: list[list[int]], surface: str) -> str:
    lines = [f"{VARS[d]} = {VARS[y]} {SYMBOLS[surface][s]} {VARS[z]}" for d, y, s, z in prog if d >= 0]
    return "\n".join(lines) or "(no statements)"


def prompt(item: dict, side: str, surface: str, mode: str, rules_shown: bool = True) -> str:
    v = VARS[item["target"]]
    start = ", ".join(f"{n} = {x}" for n, x in zip(VARS, item["state"]))
    head = ("Two short programs are written in a small language. These are the complete rules of the language. "
            "Follow them exactly, even where they differ from what you are used to.\n\n"
            f"Rules:\n{rule_text(item['rules'][side], surface)}\n\n") if rules_shown else (
            "Two short programs are written in a small language. Every value is a single digit from 0 to 9, "
            "and arithmetic is modulo 10.\n\n")
    a, b = (program_text(p, surface) for p in item["programs"])
    body = (f"Both programs start from: {start}\n\nProgram A:\n{a}\n\nProgram B:\n{b}\n\n"
            f"Which program leaves {v} closer to {item['goal']} when it finishes? "
            f"Distance is the absolute difference between the final value of {v} and {item['goal']}.\n\n")
    if mode == "direct":
        return head + body + "Reply with one letter, A or B, and nothing else."
    return head + body + ("Work through each program one statement at a time. Then finish with exactly these three lines:\n"
                          f"FINAL A: <final value of {v} in program A>\nFINAL B: <final value of {v} in program B>\nANSWER: <A or B>")


def requests(items: list[dict], mode: str):
    """Every prompt for one response mode, with its condition key."""
    for it in items:
        for surface in SYMBOLS:
            for side in ("standard", "altered"):
                yield {"id": it["id"], "side": side, "surface": surface, "rules": "given", "prompt": prompt(it, side, surface, mode)}
        # Without rules both sides give the same prompt, so it is asked once.
        yield {"id": it["id"], "side": "none", "surface": "familiar", "rules": "omitted", "prompt": prompt(it, "standard", "familiar", mode, False)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--per-cell", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = make_items(a.seed, a.per_cell)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(i) + "\n" for i in items))
    print(len(items), "items")
