"""Checks around a run: dataset manifest, model files, environment, and the format of saved responses.

  manifest <folder>         write manifest.json for items.jsonl (never overwrites)
  data <folder>             check items.jsonl against its manifest and the interpreter
  preflight <label> <folder>  check everything a job needs before the model is loaded
  format <run folder>       unreadable and truncated answers, never correctness
  compare <run> <run>       same requests in both, and how many texts differ
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..semantics import execute
from .items import OPAQUE, SYMBOLS, is_primary, item_depth, opaque_symbols, requests, transformation

VLLM = "0.23.0"
MODELS = json.loads((Path(__file__).parent / "models.json").read_text())


def sha(x: str | bytes) -> str:
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines()]


def check_labels(items: list[dict]) -> None:
    """Stored values and answers must match the interpreter, and ids must be unique."""
    if len({it["id"] for it in items}) != len(items):
        raise ValueError("item ids are not unique")
    for it in items:
        for side, rule in it["rules"].items():
            v = [int(execute(np.array([rule], np.int8), np.array([p], np.int8), np.array([it["state"]], np.int8))[0, it["target"]])
                 for p in it["programs"]]
            d = [abs(x - it["goal"]) for x in v]
            if v != it["values"][side] or d[0] == d[1] or "AB"[d[1] < d[0]] != it["answer"][side]:
                raise ValueError(f"wrong label: {it['id']} {side}")
        if (it["answer"]["standard"] != it["answer"]["altered"]) != (it["type"] == "reversal"):
            raise ValueError(f"wrong type: {it['id']}")


def build_manifest(folder: Path) -> dict:
    items = read(folder / "items.jsonl")
    check_labels(items)
    prim = [it for it in items if is_primary(it)]
    count = lambda xs: {str(k): n for k, n in sorted(Counter(xs).items())}
    reqs = {m: list(requests(items, m)) for m in ("direct", "reason")}
    for m, rs in reqs.items():
        if len({r["req"] for r in rs}) != len(rs):
            raise ValueError(f"request ids are not unique: {m}")
    return {
        "items_sha256": sha((folder / "items.jsonl").read_bytes()), "items": len(items), "primary_items": len(prim),
        "primary_by_chain_length": count(map(item_depth, prim)),
        "primary_by_operator_change": count("{}:{}".format(*transformation(it)) for it in prim),
        "primary_better_program_under_standard_rules": count(it["answer"]["standard"] for it in prim),
        "symbols": {k: list(v) for k, v in (SYMBOLS | OPAQUE).items()},
        "opaque_assignments": {n: count(" ".join(s[n]) for s in opaque_symbols(items).values()) for n in OPAQUE},
        "requests": {m: {"count": len(rs), "sha256": sha("".join(json.dumps(r) + "\n" for r in rs)),
                         "by_surface": count(r["surface"] for r in rs)} for m, rs in reqs.items()},
    }


def verify_data(folder: Path) -> dict:
    want, got = json.loads((folder / "manifest.json").read_text()), build_manifest(folder)
    if want != got:
        raise ValueError(f"{folder} does not match its manifest: {[k for k in want | got if want.get(k) != got.get(k)]}")
    return got


def model_fingerprint(path: Path) -> dict:
    """Identify a model without reading its weights. Downloads record the revision and each file's hash."""
    index = json.loads((path / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    sizes = {s: (path / s).stat().st_size for s in shards}  # fails if a file is missing
    if sum(sizes.values()) < index["metadata"]["total_size"]:
        raise ValueError(f"{path}: weight files are incomplete")
    info = path / ".cache/huggingface/download"
    revisions, hashes = set(), {}
    for s in shards:
        if (f := info / f"{s}.metadata").exists():
            revision, hashes[s] = f.read_text().split()[:2]
            revisions.add(revision)
    small = {f: sha((path / f).read_bytes()) for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                                                       "model.safetensors.index.json") if (path / f).exists()}
    return {"name": path.name, "revision": revisions.pop() if len(revisions) == 1 else None, "files_sha256": small, "weight_bytes": sizes,
            "weights_sha256_at_download": hashes}


def preflight(label: str, folder: Path) -> dict:
    spec = MODELS[label]
    m = model_fingerprint(Path(os.environ["SCRATCH"]) / spec["dir"])
    if spec["revision"] != m["revision"]:
        raise ValueError(f"{label}: revision {m['revision']}, expected {spec['revision']}")
    if (v := version("vllm")) != VLLM:
        raise ValueError(f"vLLM {v}, expected {VLLM}")
    with tempfile.TemporaryFile(dir=folder):
        pass
    d = verify_data(folder)
    return {"label": label, "role": spec["role"], "revision": m["revision"], "vllm": v, "items": d["items"],
            "requests": {k: r["count"] for k, r in d["requests"].items()}}


def format_report(run: Path) -> dict:
    from .analyse import parse

    out = {}
    for f in sorted(run.glob("*.jsonl")):
        rows, n = read(f), 0
        for r in rows:
            n += parse(r["text"], f.stem)["answer"] is None
        out[f.stem] = {"responses": len(rows), "unreadable": n / len(rows), "truncated": sum(r["finish"] == "length" for r in rows) / len(rows),
                       "longest_answer_tokens": max(r["tokens"] for r in rows), "longest_prompt_tokens": max(r["prompt_tokens"] for r in rows)}
    return out


def compare(a: Path, b: Path) -> dict:
    out = {}
    for mode in ("direct", "reason"):
        x, y = read(a / f"{mode}.jsonl"), read(b / f"{mode}.jsonl")
        if [(r["req"], r["prompt_sha"]) for r in x] != [(r["req"], r["prompt_sha"]) for r in y]:
            raise ValueError(f"{mode}: the two runs answered different requests")
        out[mode] = {"requests": len(x), "different_texts": sum(p["text"] != q["text"] for p, q in zip(x, y))}
    return out


def main(argv: list[str]) -> None:
    cmd, *args = argv
    if cmd == "manifest":
        with (Path(args[0]) / "manifest.json").open("x") as f:
            f.write(json.dumps(out := build_manifest(Path(args[0])), indent=1, ensure_ascii=False) + "\n")
    else:
        out = {"data": lambda: verify_data(Path(args[0])), "preflight": lambda: preflight(args[0], Path(args[1])),
               "format": lambda: format_report(Path(args[0])), "compare": lambda: compare(Path(args[0]), Path(args[1]))}[cmd]()
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
