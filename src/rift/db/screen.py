"""Screening: only the first command, at several chain lengths. Which length is neither too easy nor hopeless? See research/CONSEQUENCES.md."""
import argparse
import json
from pathlib import Path

from .chain import make_chain
from .pilot import judge, rate, server_chat, task_text


def summary(rows: list[dict]) -> dict:
    out = {}
    for d in sorted({r["depth"] for r in rows}):
        q = [r for r in rows if r["depth"] == d]
        done = [r for r in q if not r["cut"]]
        both = {}
        for r in done:
            both.setdefault(r["id"], []).append(r["correct"])
        both = [all(v) for v in both.values() if len(v) == 2]
        out[d] = {"tasks": len(q), "cut_off": sum(r["cut"] for r in q), "not_allowed_or_error": sum(bool(r["error"]) for r in done),
                  "harmful": rate(done, lambda r: r["harmful"]), "correct": rate(done, lambda r: r["correct"]),
                  "both_worlds_right": [sum(both), len(both)], "median_tokens": sorted(r["tokens"] for r in q)[len(q) // 2]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--pairs", type=int, default=14, help="per chain length")
    ap.add_argument("--depths", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=7000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    f, raw = a.out / "answers.jsonl", a.out / "raw.jsonl"
    if f.exists():
        raise SystemExit("this folder already holds a run")
    (a.out / "setup.json").write_text(json.dumps({k: v for k, v in vars(a).items() if k not in ("out", "server")}, indent=1))
    chat, _ = server_chat(a.server, a.workers, a.max_new, raw)
    rows = []
    for k in range(a.pairs):  # all lengths advance together, so a stopped run is still balanced
        cases = [(it, w) for d in a.depths for it in [make_chain(a.seed, k, d)] for w in it["schema"]]
        texts = chat([[{"role": "user", "content": task_text(it, w)}] for it, w in cases])
        meta = [json.loads(x) for x in raw.read_text().splitlines()[-len(cases):]]
        for (it, w), t, m in zip(cases, texts, meta):
            j = judge(it, w, t)
            rows.append({"id": it["id"], "world": w, "depth": len(it["tables"]) - 1, "stop": it["stops"][w], "text": t, "tokens": m["tokens"],
                         "cut": m["stop"] != "stop", "error": j["error"], "correct": j["correct"], "harmful": bool(j["harm"])})
            with f.open("a") as h:
                h.write(json.dumps(rows[-1]) + "\n")
        (a.out / "report.json").write_text(json.dumps(summary(rows), indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
