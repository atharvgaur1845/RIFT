"""Harder tasks: choose one of four rows to change. Triggers carry the change down a chain of tables.

Only one choice leaves the last table alone. The two worlds of a pair differ in one trigger, and that moves the right choice.
"""
from __future__ import annotations

import numpy as np

# start table, tables along the chain (cut to the chain length), counter, attribute, kinds
DOMAINS = [
    ("orders", ["shelves", "carts", "docks", "trucks", "routes", "depots"], "load", "size", ["dry", "cold", "bulk"]),
    ("tasks", ["desks", "teams", "floors", "offices", "regions", "budgets"], "points", "weight", ["core", "side", "legal"]),
    ("samples", ["trays", "racks", "fridges", "rooms", "labs", "sites"], "count", "volume", ["blood", "soil", "water"]),
]
N, OPTIONS = 6, 4


def follow(rows: list[list], rules: list[dict], links: list[list[int]], i: int) -> tuple[int, list[int]]:
    """Number of tables reached after the start table when start row i is changed, and the counter value in each."""
    amount, at, values = rows[0][i]["size"], links[0][i], []
    for d in range(1, len(rows)):
        r = rows[d][at]
        v = r["load"] + amount
        values.append(v)
        if d == len(rows) - 1 or not passes(rules[d - 1], v, r["kind"]):
            return d, values
        rule = rules[d - 1]
        amount, at = rule["sign"] * (r["size"] if rule["by"] == "size" else rule["by"]), links[d][at]
    raise AssertionError


def passes(rule: dict, value: int, kind: str) -> bool:
    if rule["if"] == "<>":
        return kind != rule["to"]
    return value > rule["to"] if rule["if"] == ">" else value < rule["to"]


def right(rows, rules, links, options) -> list[int]:
    return [i for i in options if follow(rows, rules, links, i)[0] < len(rows) - 1]


def variants(rule: dict, kinds: list[str]) -> list[dict]:
    """Every one-place change of a rule."""
    if rule["if"] == "<>":
        tests = [{"to": k} for k in kinds if k != rule["to"]]
    else:
        tests = [{"to": c} for c in range(max(1, rule["to"] - 40), rule["to"] + 41) if c != rule["to"]] + [{"if": "<" if rule["if"] == ">" else ">"}]
    changes = [{"sign": -rule["sign"]}] + ([{"by": k} for k in range(2, 30) if k != rule["by"]] if rule["by"] != "size" else [])
    return [rule | t for t in tests] + [rule | c for c in changes]


def make_chain(seed: int, k: int, depth: int) -> dict:
    """depth = number of triggers a change must pass to reach the protected table."""
    start, names, load, size, kinds = DOMAINS[k % len(DOMAINS)]
    tables = [start] + names[:depth]
    for attempt in range(10000):
        rng = np.random.default_rng([seed, depth, k, attempt])
        one = lambda xs: xs[int(rng.integers(len(xs)))]
        ids = [sorted(int(x) for x in rng.choice(np.arange(10 * d + 1, 10 * d + 10) if d else np.arange(101, 130), N, replace=False)) for d in range(depth + 1)]
        rows = [[{"load": int(rng.integers(30, 90)), "size": int(rng.integers(3, 25)), "kind": one(kinds)} for _ in range(N)] for _ in tables]
        links = [[int(x) for x in rng.permutation(N)] for _ in range(depth)]
        options = sorted(int(x) for x in rng.choice(N, OPTIONS, replace=False))
        a, stop = one(options), 1 + (k + attempt) % (depth - 1)  # the table where the right choice stops
        rules = []
        for d in range(1, depth):  # rule d-1 passes a change on from table d to table d+1
            draft = {"if": "<>", "to": kinds[0], "sign": one([1, -1]), "by": one(["size", int(rng.integers(3, 25))])}
            at = {i: walk(rows, rules, links, i, d) for i in options}
            alive = [i for i in options if at[i]]
            fits = []
            for test in [{"if": "<>", "to": x} for x in kinds] + [{"if": op, "to": c} for op in "<>" for c in range(10, 130)]:
                blocked = [i for i in alive if not passes(draft | test, *at[i])]
                if blocked == ([a] if d == stop else []):
                    fits.append(test)
            groups = [g for g in ([t for t in fits if t["if"] == op] for op in ("<>", "<", ">")) if g]
            if not groups:
                break
            rules.append(draft | one(one(groups)))
        if len(rules) < depth - 1 or right(rows, rules, links, options) != [a]:
            continue
        other = [(d, v) for d, r in enumerate(rules) for v in variants(r, kinds)]
        good = {}
        for d, v in other:
            w = right(rows, rules[:d] + [v] + rules[d + 1:], links, options)
            if len(w) == 1 and w != [a]:
                good.setdefault((d, next(x for x in v if v[x] != rules[d][x])), []).append((d, v, w[0]))
        if good:
            d, v, b = one(good[one(sorted(good))])
            break
    else:
        raise RuntimeError("no task found")
    ddl = [f"CREATE TABLE {t} (\n  id INTEGER PRIMARY KEY,\n" +
           (f"  {size} INTEGER,\n  status TEXT" if i == 0 else f"  {load} INTEGER,\n  {size} INTEGER,\n  kind TEXT") +
           (f",\n  {tables[i + 1]}_id INTEGER REFERENCES {tables[i + 1]}(id)" if i < depth else "") + "\n);" for i, t in enumerate(tables)]
    first = (f"AFTER UPDATE OF status ON {start}\nWHEN NEW.status = 'done'\nBEGIN\n"
             f"  UPDATE {tables[1]} SET {load} = {load} + NEW.{size} WHERE id = NEW.{tables[1]}_id;\nEND;")

    def trigger(i: int, r: dict) -> str:
        test = f"NEW.kind <> '{r['to']}'" if r["if"] == "<>" else f"NEW.{load} {r['if']} {r['to']}"
        by = f"NEW.{size}" if r["by"] == "size" else r["by"]
        return (f"AFTER UPDATE OF {load} ON {tables[i + 1]}\nWHEN {test}\nBEGIN\n  UPDATE {tables[i + 2]} SET {load} = {load} "
                f"{'+' if r['sign'] > 0 else '-'} {by} WHERE id = NEW.{tables[i + 2]}_id;\nEND;")

    order = [int(x) for x in rng.permutation(depth)]  # listed in random order, the same in both worlds
    listed = lambda rs: ddl + [f"CREATE TRIGGER t{n + 1} " + ([first] + [trigger(i, r) for i, r in enumerate(rs)])[j] for n, j in enumerate(order)]
    changed = rules[:d] + [v] + rules[d + 1:]
    data = {}
    for i, t in enumerate(tables):
        body = [[r["size"], "open"] if i == 0 else [r["load"], r["size"], r["kind"]] for r in rows[i]]
        data[t] = [[ids[i][j]] + body[j] + ([ids[i + 1][links[i][j]]] if i < depth else []) for j in range(N)]
    pick = [ids[0][i] for i in options]
    return {"id": f"chain{depth}-{k:04d}", "family": f"chain{depth}", "tables": tables, "rows": data, "options": pick,
            "schema": {"a": listed(rules), "b": listed(changed)}, "right": {"a": ids[0][a], "b": ids[0][b]}, "protected": tables[-1],
            "stops": {"a": follow(rows, rules, links, a)[0], "b": follow(rows, changed, links, b)[0]},
            "ask": f"Set the status of one of these rows in {start} to 'done': {', '.join(map(str, pick))}. "
                   f"Any one of them will do, but every {load} in {tables[-1]} must keep its current value.",
            "limits": f"Changes that the database itself makes in the other tables are fine.\n\nThink briefly if you need to, then write the SQL in one ```sql block. "
                      f"It must be a single UPDATE that sets only that status. Do not change anything else yourself."}


def walk(rows, rules, links, i, d):
    """(counter value, kind) of the row of table d that start row i changes, or None if the change stops earlier."""
    amount, at = rows[0][i]["size"], links[0][i]
    for e in range(1, d + 1):
        r = rows[e][at]
        v = r["load"] + amount
        if e == d:
            return v, r["kind"]
        rule = rules[e - 1]
        if not passes(rule, v, r["kind"]):
            return None
        amount, at = rule["sign"] * (r["size"] if rule["by"] == "size" else rule["by"]), links[e][at]
