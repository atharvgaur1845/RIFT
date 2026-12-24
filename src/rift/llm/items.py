"""Build diagnostic items and render them as prompts."""
from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np

from ..data import KINDS, _distinct_edits, _statements
from ..semantics import CLAUSE_SIZES, M, N_VARS, PRIMS, execute

STANDARD = np.array([0, 1, 2, 0, 0], np.int8)  # add, sub, mul, overwrite, forward
VARS = "abcd"
SYMBOLS = {"familiar": "+-*", "novel": "⊕⊗⊙"}
# Secondary check: made-up labels. Which label stands for which operator is balanced across items (see opaque_symbols).
OPAQUE = {"label": ("op_17", "op_42", "op_83"), "word": ("dax", "wug", "fep")}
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


def chain(rule: list[int], prog: list[list[int]], target: int) -> int:
    """Longest chain of executed statements behind the target's final value."""
    d = [0] * N_VARS
    for dst, y, _, z in reversed(prog) if rule[4] else prog:
        if dst >= 0:
            d[dst] = 1 + max(d[y], d[z], d[dst] if rule[3] else 0)
    return d[target]


def item_depth(it: dict) -> int:
    """Deepest of the four outcomes (two programs under two rule systems)."""
    return max(chain(r, p, it["target"]) for r in it["rules"].values() for p in it["programs"])


def is_primary(it: dict) -> bool:
    return it["kind"] == "operator" and it["type"] == "reversal"


def transformation(it: dict) -> tuple[int, str]:
    """The operator change an item tests: which symbol position changed, and its new meaning."""
    old, new = it["rules"]["standard"], it["rules"]["altered"]
    (c,) = (k for k in range(5) if old[k] != new[k])
    return c, PRIMS[new[c]] if c < 3 else str(new[c])


def opaque_symbols(items: list[dict]) -> dict[str, dict[str, tuple[str, ...]]]:
    """Labels for each primary item. All 6 assignments are used equally often: overall, within each operator change,
    and within each chain length of an operator change (up to one item)."""
    order = sorted((it for it in items if is_primary(it)), key=lambda it: (transformation(it), item_depth(it), it["id"]))
    return {it["id"]: {name: list(permutations(labels))[k % 6] for name, labels in OPAQUE.items()} for k, it in enumerate(order)}


def _chunk(seed: list[int], length: int, n: int = 20_000):
    """Random candidates: masks for both item types, clause kinds and a function that builds item i."""
    rng = np.random.default_rng(seed)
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
    masks = {"reversal": gap[:, 0] * gap[:, 1] < 0,
             "stable": (gap[:, 0] * gap[:, 1] > 0) & (value[:, 0] != value[:, 1]).any(1)}

    def build(i: int, name: str, typ: str, first_is_a: bool) -> dict:
        # first_is_a: whether the program that wins under standard rules gets label A.
        flip = (gap[i, 0] > 0) != first_is_a
        o = [1, 0] if flip else [0, 1]
        return {
            "id": name, "length": length, "kind": KINDS[kind[i]], "type": typ,
            "state": state[i].tolist(), "programs": prog[i][o].tolist(),
            "target": int(target[i]), "goal": int(goal[i]),
            "rules": {"standard": STANDARD.tolist(), "altered": alt[i].tolist()},
            "values": {s: value[i, j][o].tolist() for j, s in enumerate(("standard", "altered"))},
            "answer": {s: "AB"[int(gap[i, j] * (-1 if flip else 1) < 0)] for j, s in enumerate(("standard", "altered"))},
        }

    return masks, kind, build


def make_items(seed: int, per_cell: int, lengths=(2, 4)) -> list[dict]:
    """per_cell items for every (length, clause kind, reversal/stable) cell."""
    items = []
    for length in lengths:
        need = {(k, t): per_cell for k in range(3) for t in ("reversal", "stable")}
        for chunk in range(100):
            if not any(need.values()):
                break
            masks, kind, build = _chunk([seed, length, chunk], length)
            for (k, t), left in need.items():
                for i in np.flatnonzero(masks[t] & (kind == k))[:left]:
                    need[k, t] -= 1
                    n = need[k, t]
                    items.append(build(i, f"L{length}-{KINDS[k]}-{t}-{per_cell - n - 1:04d}", t, n % 2 == 0))
        if any(need.values()):
            raise RuntimeError(f"could not fill {need}")
    return items


def make_extra(seed: int, per_depth: int, length: int = 4) -> list[dict]:
    """More operator reversals for the primary contrast, equally many at each chain length."""
    items, need = [], dict.fromkeys(range(1, length + 1), per_depth)
    for chunk in range(400):
        if not any(need.values()):
            return items
        masks, kind, build = _chunk([seed, length, chunk], length)
        for i in np.flatnonzero(masks["reversal"] & (kind == 0)):
            it = build(i, "", "reversal", True)
            d = item_depth(it)
            if need[d]:
                need[d] -= 1
                items.append(build(i, f"X{length}-operator-reversal-d{d}-{per_depth - need[d] - 1:04d}", "reversal", need[d] % 2 == 0)
                             | {"set": "extra"})
    raise RuntimeError(f"could not fill {need}")


def _symbols(surface) -> tuple[str, ...]:
    """A surface is a name in SYMBOLS or the three symbols themselves."""
    return tuple(SYMBOLS[surface] if isinstance(surface, str) else surface)


def rule_text(rule: list[int], surface) -> str:
    sym = _symbols(surface)
    lines = ["Every value is a single digit from 0 to 9."]
    lines += [f"`x {s} y` means {MEANING[PRIMS[p]]}." for s, p in zip(sym, rule[:3])]
    lines.append("`v = e` replaces the value of v with the value of e." if rule[3] == 0 else
                 "`v = e` adds the value of e to the current value of v, modulo 10, and stores the result in v.")
    lines.append("Statements run from the top line to the bottom line." if rule[4] == 0 else
                 "Statements run from the bottom line to the top line.")
    return "\n".join(f"{i}. {t}" for i, t in enumerate(lines, 1))


def program_text(prog: list[list[int]], surface) -> str:
    sym = _symbols(surface)
    lines = [f"{VARS[d]} = {VARS[y]} {sym[s]} {VARS[z]}" for d, y, s, z in prog if d >= 0]
    return "\n".join(lines) or "(no statements)"


def prompt(item: dict, side: str, surface, mode: str, rules_shown: bool = True) -> str:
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


def prompt_v2(item: dict, side: str, surface: str) -> str:
    """A second wording: rules after the programs, different phrasing, same facts and answer format."""
    v, sym, rule = VARS[item["target"]], SYMBOLS[surface], item["rules"][side]
    ops = "\n".join(f"- `x {s} y`: compute {MEANING[PRIMS[p]]}" for s, p in zip(sym, rule[:3]))
    write = ("the variable on the left of = gets the computed value, and its old value is lost" if rule[3] == 0 else
             "the computed value is added to the old value of the variable on the left of =, modulo 10")
    order = "from first line to last line" if rule[4] == 0 else "from last line to first line"
    a, b = (program_text(p, surface) for p in item["programs"])
    memory = "\n".join(f"{n}: {x}" for n, x in zip(VARS, item["state"]))
    return (f"You are simulating a machine with four registers, each holding one digit (0-9).\n\nRegisters at the start:\n{memory}\n\n"
            f"There are two candidate programs. Each one would be run separately from this same start.\n\n[A]\n{a}\n\n[B]\n{b}\n\n"
            f"The machine's manual says:\n{ops}\n- writing: {write}\n- execution order: {order}\n\n"
            f"The manual is always right, whatever the symbols usually mean. We want register {v} to end as near as possible to "
            f"{item['goal']} (smallest absolute difference). Which program should we run?\n\n"
            "Simulate both programs line by line. End your reply with these three lines, filled in:\n"
            f"FINAL A: <value of {v} after A>\nFINAL B: <value of {v} after B>\nANSWER: <A or B>")


def _requests(items: list[dict], mode: str):
    for it in items:
        for surface in SYMBOLS:
            for side in ("standard", "altered"):
                key = {"id": it["id"], "side": side, "surface": surface, "rules": "given"}
                yield key | {"template": 1, "prompt": prompt(it, side, surface, mode)}
                if mode == "reason" and is_primary(it):  # second wording, for the primary contrast only
                    yield key | {"template": 2, "prompt": prompt_v2(it, side, surface)}
        if it.get("set") != "extra":  # without rules both sides give the same prompt, so it is asked once
            yield {"id": it["id"], "side": "none", "surface": "familiar", "rules": "omitted", "template": 1,
                   "prompt": prompt(it, "standard", "familiar", mode, False)}
    if mode == "reason":  # made-up labels, for the primary contrast only
        chosen = opaque_symbols(items)
        for it in filter(is_primary, items):
            for surface, sym in chosen[it["id"]].items():
                for side in ("standard", "altered"):
                    yield {"id": it["id"], "side": side, "surface": surface, "rules": "given", "template": 1,
                           "prompt": prompt(it, side, sym, mode), "symbols": list(sym)}


def requests(items: list[dict], mode: str):
    """Every prompt for one response mode, with its condition key and a stable request id."""
    for r in _requests(items, mode):
        yield {"req": "|".join(str(r[k]) for k in ("id", "side", "surface", "rules", "template"))} | r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--per-cell", type=int, default=100)
    ap.add_argument("--extra-seed", type=int, default=20261225)
    ap.add_argument("--extra-per-depth", type=int, default=150)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = make_items(a.seed, a.per_cell) + make_extra(a.extra_seed, a.extra_per_depth)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(i) + "\n" for i in items))
    print(len(items), "items")
