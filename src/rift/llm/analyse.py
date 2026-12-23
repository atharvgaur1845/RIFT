"""Score responses and test the hypotheses in research/LLM_DIAGNOSTIC.md."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

SIDES, SURFACES = ("standard", "altered"), ("familiar", "novel")


def parse(text: str, mode: str) -> dict:
    """Extract the answer and stated values. Missing parts are None and count as wrong."""
    if mode == "direct":
        m = re.fullmatch(r"\W*(?:Program\s+)?([AB])\W*", text.strip(), re.I)
        return {"answer": m[1].upper() if m else None, "values": [None, None]}
    clean = re.sub(r"[*`$]", "", text)
    last = lambda p: (re.findall(p, clean, re.I) or [None])[-1]
    val = lambda x: None if (v := last(rf"FINAL\s+{x}\s*:\s*<?(?:[a-d]\s*=\s*)?(\d+)\b")) is None else int(v)
    ans = last(r"ANSWER\s*:\s*<?(?:Program\s+)?([AB])\b")
    return {"answer": ans and ans.upper(), "values": [val("A"), val("B")]}


def table(items: list[dict], rows: list[dict], mode: str) -> dict:
    """Arrays indexed by item: correct[side, surface], habit counts, omitted-rule choice."""
    idx = {it["id"]: i for i, it in enumerate(items)}
    n = len(items)
    ok = np.full((n, 2, 2), np.nan)
    default = np.full(n, np.nan)
    wrong, habit = np.zeros((n, 2)), np.zeros((n, 2))
    bad = cut = 0
    for r in rows:
        i, it, p = idx[r["id"]], items[idx[r["id"]]], parse(r["text"], mode)
        bad += p["answer"] is None
        cut += r["finish"] == "length"
        if r["rules"] == "omitted":
            default[i] = p["answer"] == it["answer"]["standard"]
            continue
        s, f = SIDES.index(r["side"]), SURFACES.index(r["surface"])
        ok[i, s, f] = p["answer"] == it["answer"][r["side"]]
        if r["side"] == "altered":
            for v, new, old in zip(p["values"], it["values"]["altered"], it["values"]["standard"]):
                if v is not None and new != old and v != new:
                    wrong[i, f] += 1
                    habit[i, f] += v == old
    if np.isnan(ok).any() or np.isnan(default).any():
        raise ValueError("responses are missing for some items")
    return {"ok": ok, "default": default, "wrong": wrong, "habit": habit,
            "unparsed": bad / len(rows), "truncated": cut / len(rows)}


def boot(stat, n: int, reps: int = 5000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    b = np.array([stat(rng.integers(0, n, n)) for _ in range(reps)])
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    p = min(1.0, 2 * (min((b <= 0).sum(), (b >= 0).sum()) + 1) / (reps + 1))
    return {"value": float(stat(np.arange(n))), "low": float(lo), "high": float(hi), "p": float(p)}


def chain(rule: list[int], prog: list[list[int]], target: int) -> int:
    """Longest chain of executed statements behind the target's final value."""
    d = [0] * 4
    for dst, y, _, z in reversed(prog) if rule[4] else prog:
        if dst >= 0:
            d[dst] = 1 + max(d[y], d[z], d[dst] if rule[3] else 0)
    return d[target]


def item_depth(it: dict) -> int:
    """Deepest of the four outcomes (two programs under two rule systems)."""
    return max(chain(r, p, it["target"]) for r in it["rules"].values() for p in it["programs"])


def matched_gap(rev: np.ndarray, rev_depth: np.ndarray, sta: np.ndarray, sta_depth: np.ndarray, reps: int = 5000) -> dict:
    """Stable minus reversal accuracy within each depth, weighted by the depths of reversals."""
    rng = np.random.default_rng(0)
    ds = np.intersect1d(rev_depth, sta_depth)
    pairs = [(rev[rev_depth == d], sta[sta_depth == d]) for d in ds]
    w = np.array([len(a) for a, _ in pairs]) / sum(len(a) for a, _ in pairs)
    draw = lambda x: x[rng.integers(0, len(x), (reps, len(x)))].mean(1)
    b = sum(k * (draw(y) - draw(x)) for k, (x, y) in zip(w, pairs))
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"value": float(sum(k * (y.mean() - x.mean()) for k, (x, y) in zip(w, pairs))), "low": float(lo), "high": float(hi),
            "reversals_covered": float(np.isin(rev_depth, ds).mean())}


def analyse(items: list[dict], rows: list[dict], mode: str) -> dict:
    t = table(items, rows, mode)
    col = lambda k: np.array([it[k] for it in items])
    kind, typ, length = col("kind"), col("type"), col("length")
    ok, both = t["ok"], t["ok"].all(1)
    cells = [{"type": y, "kind": k, "length": int(z), "surface": f, "n": int(m.sum()),
              "standard": float(ok[m, 0, j].mean()), "altered": float(ok[m, 1, j].mean()), "both": float(both[m, j].mean())}
             for y in ("reversal", "stable") for k in ("operator", "write", "order") for z in np.unique(length)
             for j, f in enumerate(SURFACES) if (m := (typ == y) & (kind == k) & (length == z)).any()]
    depth = np.array([item_depth(it) for it in items])
    by_depth = [{"type": y, "depth": int(d), "surface": f, "n": int(m.sum()), "standard": float(ok[m, 0, j].mean()),
                 "altered": float(ok[m, 1, j].mean()), "both": float(both[m, j].mean())}
                for y in ("reversal", "stable") for d in np.unique(depth)
                for j, f in enumerate(SURFACES) if (m := (typ == y) & (depth == d)).any()]
    op = (kind == "operator") & (typ == "reversal")
    o = ok[op]
    did = (o[:, 1, 1] - o[:, 1, 0]) - (o[:, 0, 1] - o[:, 0, 0])
    did_depth = {int(d): {"value": float(did[depth[op] == d].mean()), "n": int((depth[op] == d).sum())} for d in np.unique(depth[op])}
    rev, sta = both[typ == "reversal", 0], both[typ == "stable", 0]
    nr = len(rev)
    pooled = np.concatenate([rev, sta])
    hk = kind == "operator"
    w, h = t["wrong"][hk], t["habit"][hk]
    rate = lambda i: h[i].sum(0) / np.maximum(w[i].sum(0), 1e-9)
    rng_pair = lambda i: pooled[nr:][i % len(sta)].mean() - pooled[:nr][i % nr].mean()
    return {
        "unparsed": t["unparsed"], "truncated": t["truncated"], "cells": cells, "by_depth": by_depth,
        "default_choice_matches_standard": float(t["default"].mean()),
        "L1_did": boot(lambda i: did[i].mean(), len(did)),
        "L2_stable_minus_reversal_both_familiar": boot(rng_pair, max(nr, len(sta))),
        "L1_did_by_depth": did_depth,
        "L2_depth_matched": matched_gap(rev, depth[typ == "reversal"], sta, depth[typ == "stable"]),
        "L3_habit_familiar_minus_novel": boot(lambda i: rate(i)[0] - rate(i)[1], int(hk.sum())) if mode == "reason" else None,
        "habit_rate": dict(zip(SURFACES, map(float, rate(np.arange(int(hk.sum())))))) if mode == "reason" else None,
        "wrong_values": dict(zip(SURFACES, map(int, w.sum(0)))),
    }


def holm(ps: list[float]) -> list[float]:
    order, out, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - r)))
        out[i] = run
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="holds items.jsonl and <model>/<mode>.jsonl")
    a = ap.parse_args()
    read = lambda p: [json.loads(x) for x in p.read_text().splitlines()]
    items, rep = read(a.root / "items.jsonl"), {}
    for f in sorted(a.root.glob("*/*.jsonl")):
        rep.setdefault(f.stem, {})[f.parent.name] = analyse(items, read(f), f.stem)
    if rep.get("reason"):
        names = list(rep["reason"])
        for n, p in zip(names, holm([rep["reason"][m]["L1_did"]["p"] for m in names])):
            rep["reason"][n]["L1_did"]["p_holm"] = p
    (a.root / "report.json").write_text(json.dumps(rep, indent=1))
    for mode, models in rep.items():
        for name, r in models.items():
            print(f"\n{name} [{mode}] unparsed={r['unparsed']:.1%} truncated={r['truncated']:.1%} L1={r['L1_did']}")
            for c in r["cells"]:
                print("  {type:9}{kind:9} L{length} {surface:9} std={standard:.2f} alt={altered:.2f} both={both:.2f} n={n}".format(**c))
            for c in r["by_depth"]:
                print("  {type:9}chain {depth} {surface:9} std={standard:.2f} alt={altered:.2f} both={both:.2f} n={n}".format(**c))


if __name__ == "__main__":
    main()
