"""Score responses and test the hypotheses in research/LLM_DIAGNOSTIC.md."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .items import item_depth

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


def table(items: list[dict], rows: list[dict], mode: str, need_default: bool = True) -> dict:
    """Arrays indexed by item: correct[side, surface], value scores, habit counts, omitted-rule choice."""
    idx = {it["id"]: i for i, it in enumerate(items)}
    n = len(items)
    ok, val, follows = (np.full((n, 2, 2), np.nan) for _ in range(3))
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
        if not np.isnan(ok[i, s, f]):
            raise ValueError(f"two responses for one condition of {r['id']}")
        ok[i, s, f] = p["answer"] == it["answer"][r["side"]]
        val[i, s, f] = p["values"] == it["values"][r["side"]]
        if None not in p["values"] and p["answer"]:
            a, b = (abs(v - it["goal"]) for v in p["values"])
            if a != b:  # does the choice follow from the model's own stated values?
                follows[i, s, f] = (p["answer"] == "A") == (a < b)
        if r["side"] == "altered":
            for v, new, old in zip(p["values"], it["values"]["altered"], it["values"]["standard"]):
                if v is not None and new != old and v != new:
                    wrong[i, f] += 1
                    habit[i, f] += v == old
    if np.isnan(ok).any() or (need_default and np.isnan(default).any()):
        raise ValueError("responses are missing for some items")
    return {"ok": ok, "val": val, "follows": follows, "default": default, "wrong": wrong, "habit": habit,
            "unparsed": bad / len(rows), "truncated": cut / len(rows)}


def boot(stat, n: int, reps: int = 5000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    b = np.array([stat(rng.integers(0, n, n)) for _ in range(reps)])
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    p = min(1.0, 2 * (min((b <= 0).sum(), (b >= 0).sum()) + 1) / (reps + 1))
    return {"value": float(stat(np.arange(n))), "low": float(lo), "high": float(hi), "p": float(p)}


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


def primary(items: list[dict], rows: list[dict], mode: str) -> dict:
    """L1 on operator reversals, with each condition, each chain length, and values apart from choices."""
    t = table(items, rows, mode, need_default=False)
    o, depth = t["ok"], np.array([item_depth(it) for it in items])
    did = (o[:, 1, 1] - o[:, 1, 0]) - (o[:, 0, 1] - o[:, 0, 0])
    grid = lambda x: {f"{s}/{f}": None if np.isnan(x[:, i, j]).all() else float(np.nanmean(x[:, i, j]))
                      for i, s in enumerate(SIDES) for j, f in enumerate(SURFACES)}
    return {"n": len(items), "unparsed": t["unparsed"], "truncated": t["truncated"],
            "L1_did": boot(lambda i: did[i].mean(), len(did)),
            "by_depth": {int(d): {"L1": float(did[depth == d].mean()), "n": int((depth == d).sum()), "choice": grid(o[depth == d])}
                         for d in np.unique(depth)},
            "choice_correct": grid(o), "both_correct": dict(zip(SURFACES, map(float, o.all(1).mean(0)))),
            "both_values_correct": grid(t["val"]) if mode == "reason" else None,
            "choice_follows_own_values": grid(t["follows"]) if mode == "reason" else None}


def analyse(items: list[dict], rows: list[dict], mode: str) -> dict:
    """Primary contrast on all operator reversals; everything else on the balanced core items."""
    is_primary = {it["id"] for it in items if it["kind"] == "operator" and it["type"] == "reversal"}
    prim = [it for it in items if it["id"] in is_primary]
    pick = lambda k: [r for r in rows if r["id"] in is_primary and r["rules"] == "given" and r["template"] == k]
    items = [it for it in items if it.get("set") != "extra"]
    core = {it["id"] for it in items}
    t = table(items, [r for r in rows if r["id"] in core and r["template"] == 1], mode)
    col = lambda k: np.array([it[k] for it in items])
    kind, typ, length, depth = col("kind"), col("type"), col("length"), np.array([item_depth(it) for it in items])
    ok, both = t["ok"], t["ok"].all(1)

    def cell(m, j, **key):
        return key | {"surface": SURFACES[j], "n": int(m.sum()), "standard": float(ok[m, 0, j].mean()),
                      "altered": float(ok[m, 1, j].mean()), "both": float(both[m, j].mean())}

    types = ("reversal", "stable")
    cells = [cell(m, j, type=y, kind=k, length=int(z)) for y in types for k in ("operator", "write", "order")
             for z in np.unique(length) for j in (0, 1) if (m := (typ == y) & (kind == k) & (length == z)).any()]
    by_depth = [cell(m, j, type=y, depth=int(d)) for y in types for d in np.unique(depth)
                for j in (0, 1) if (m := (typ == y) & (depth == d)).any()]
    rev, sta = both[typ == "reversal", 0], both[typ == "stable", 0]
    nr = len(rev)
    pooled = np.concatenate([rev, sta])
    hk = kind == "operator"
    w, h = t["wrong"][hk], t["habit"][hk]
    rate = lambda i: h[i].sum(0) / np.maximum(w[i].sum(0), 1e-9)
    rng_pair = lambda i: pooled[nr:][i % len(sta)].mean() - pooled[:nr][i % nr].mean()
    first = primary(prim, pick(1), mode)
    return {
        "unparsed": t["unparsed"], "truncated": t["truncated"], "L1_did": first["L1_did"],
        "primary": first, "primary_second_wording": primary(prim, pick(2), mode) if mode == "reason" else None,
        "cells": cells, "by_depth": by_depth,
        "default_choice_matches_standard": float(t["default"].mean()),
        "L2_stable_minus_reversal_both_familiar": boot(rng_pair, max(nr, len(sta))),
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
            for label in ("primary", "primary_second_wording"):
                if r[label]:
                    print(f"  {label}:", json.dumps({k: v for k, v in r[label].items() if k != "by_depth"}))
            for c in r["cells"]:
                print("  {type:9}{kind:9} L{length} {surface:9} std={standard:.2f} alt={altered:.2f} both={both:.2f} n={n}".format(**c))
            for c in r["by_depth"]:
                print("  {type:9}chain {depth} {surface:9} std={standard:.2f} alt={altered:.2f} both={both:.2f} n={n}".format(**c))


if __name__ == "__main__":
    main()
