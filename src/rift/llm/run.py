"""Query a model with vLLM (offline, greedy). Answers are never shown to the model.

Requests are answered in fixed batches. Each finished batch is appended to <mode>.partial and flushed to disk. A
restarted run drops an unfinished last batch and continues, so every batch always holds the same requests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

from .analyse import parse
from .checks import model_fingerprint, sha, verify_data
from .items import OPAQUE, SYMBOLS, requests

MAX_TOKENS = {"direct": 8, "reason": 1536}
BATCH = 512
MAX_UNPARSED = 0.25
MEMORY_GIB = 64  # the same on every card, so the way requests are grouped does not depend on its size
MAX_SEQS = 256
STOPPED = 75  # exit code of --stop-after


def expected(items: list[dict], mode: str) -> list[dict]:
    return [r | {"prompt_sha": sha(r["prompt"])[:16]} for r in requests(items, mode)]


def ask(llm, params, reqs: list[dict], thinking_switch: bool) -> list[dict]:
    kw = {"enable_thinking": False} if thinking_switch else {}
    outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in reqs], params, chat_template_kwargs=kw)
    return [{k: v for k, v in r.items() if k != "prompt"} |
            {"text": o.outputs[0].text, "finish": o.outputs[0].finish_reason, "tokens": len(o.outputs[0].token_ids),
             "prompt_tokens": len(o.prompt_token_ids)}
            for r, o in zip(reqs, outs, strict=True)]


def check_rows(rows: list[dict], reqs: list[dict]) -> None:
    """Rows must be the first len(rows) requests, in order. This rules out gaps, duplicates and changed prompts."""
    if len(rows) > len(reqs):
        raise ValueError(f"{len(rows)} responses for {len(reqs)} requests")
    for i, (a, b) in enumerate(zip(rows, reqs)):
        if (a["req"], a["prompt_sha"]) != (b["req"], b["prompt_sha"]):
            raise ValueError(f"response {i} is for {a['req']}, expected {b['req']}")


def recover(path: Path, reqs: list[dict], batch: int) -> list[dict]:
    """Read a checkpoint and cut it back to its last complete batch."""
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    if lines and not lines[-1].endswith(b"\n"):  # killed in the middle of a write
        lines.pop()
    rows = [json.loads(x) for x in lines]
    check_rows(rows, reqs)
    keep = len(rows) if len(rows) == len(reqs) else len(rows) // batch * batch
    os.truncate(path, sum(map(len, lines[:keep])))
    return rows[:keep]


def append(path: Path, rows: list[dict]) -> None:
    with path.open("a") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
        f.flush()
        os.fsync(f.fileno())


def same_settings(path: Path, settings: dict) -> None:
    """Refuse to continue a checkpoint that was made with other settings."""
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(settings, indent=1))
        tmp.rename(path)
    elif (old := json.loads(path.read_text())) != json.loads(json.dumps(settings)):
        sys.exit(f"{path}: settings changed since this run began: {[k for k in settings if old.get(k) != settings[k]]}")


def check_readable(rows: list[dict], mode: str) -> None:
    """Stop early if answers cannot be read. This looks at format only, never at correctness."""
    if mode == "reason" and rows:
        bad = sum(parse(r["text"], mode)["answer"] is None for r in rows) / len(rows)
        if bad > MAX_UNPARSED:
            sys.exit(f"stopped: {bad:.1%} of the first batch has no readable answer")


def memory_share() -> float:
    import torch

    return min(0.9, MEMORY_GIB * 2**30 / torch.cuda.get_device_properties(0).total_memory)


def symbol_tokens(tokenizer) -> dict:
    """Token ids of every operator symbol, written after a space as in the prompts."""
    return {name: {s: tokenizer.encode(" " + s, add_special_tokens=False) for s in sym} for name, sym in (SYMBOLS | OPAQUE).items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", type=Path, required=True, help="manifest.json must be in the same folder")
    ap.add_argument("--modes", choices=MAX_TOKENS, nargs="+", default=list(MAX_TOKENS))
    ap.add_argument("--out-dir", type=Path, required=True, help="writes <mode>.jsonl; finished modes are skipped")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--stop-after", type=int, help="for testing recovery: die after this many batches, leaving half a batch behind")
    a = ap.parse_args()
    todo = [m for m in a.modes if not (a.out_dir / f"{m}.jsonl").exists()]
    if not todo:
        print("already done:", a.out_dir)
        return
    manifest = verify_data(a.items.parent)
    items = [json.loads(x) for x in a.items.read_text().splitlines()]
    # The default top-k/top-p sampler is compiled on first use, and the cluster has no working compiler set up for it.
    # Greedy decoding never uses it, but vLLM runs it once at start-up.
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from vllm import LLM, SamplingParams, __version__

    a.out_dir.mkdir(parents=True, exist_ok=True)
    shared = {"model": model_fingerprint(Path(a.model)), "items_sha256": manifest["items_sha256"], "vllm": __version__,
              "batch": a.batch, "gpus": a.gpus, "memory_gib": MEMORY_GIB, "max_seqs": MAX_SEQS, "temperature": 0, "seed": 0, "max_model_len": 4096}
    for mode in todo:
        same_settings(a.out_dir / f"{mode}.settings.json",
                      shared | {"mode": mode, "max_tokens": MAX_TOKENS[mode], "requests": manifest["requests"][mode]})
    qwen3 = "Qwen3" in a.model
    t = time.time()
    # Eager mode: torch.compile calls nvcc, which is not set up on the cluster.
    llm = LLM(a.model, tensor_parallel_size=a.gpus, max_model_len=4096, max_num_seqs=MAX_SEQS,
              gpu_memory_utilization=memory_share(), seed=0, enforce_eager=True)
    load = time.time() - t
    (a.out_dir / "symbol_tokens.json").write_text(json.dumps(symbol_tokens(llm.get_tokenizer()), indent=1, ensure_ascii=False))
    asked = 0
    for mode in todo:
        reqs, part, log = expected(items, mode), a.out_dir / f"{mode}.partial", a.out_dir / f"{mode}.log"
        rows = recover(part, reqs, a.batch)
        print(f"{mode}: {len(rows)} of {len(reqs)} already answered", flush=True)
        check_readable(rows[:a.batch], mode)
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS[mode])
        while len(rows) < len(reqs):
            t = time.time()
            new = ask(llm, params, reqs[len(rows):len(rows) + a.batch], qwen3)
            if a.stop_after is not None and asked == a.stop_after:
                append(part, new[: len(new) // 2])
                os._exit(STOPPED)
            append(part, new)
            asked += 1
            rows += new
            append(log, [{"batch": (len(rows) - 1) // a.batch, "requests": len(new), "seconds": round(time.time() - t, 2),
                          "load_seconds": round(load, 1), "prompt_tokens": sum(r["prompt_tokens"] for r in new),
                          "tokens": sum(r["tokens"] for r in new), "host": socket.gethostname(),
                          "job": os.environ.get("SLURM_JOB_ID"), "finished": time.strftime("%F %T")}])
            print(f"{mode}: {len(rows)}/{len(reqs)}", flush=True)
            if len(rows) <= a.batch:
                check_readable(rows, mode)
        saved = [json.loads(x) for x in part.read_text().splitlines()]  # check what is on disk, not what is in memory
        check_rows(saved, reqs)
        if len(saved) != len(reqs):
            sys.exit(f"{part}: {len(saved)} responses for {len(reqs)} requests")
        (a.out_dir / f"{mode}.meta.json").write_text(json.dumps(
            {"responses": len(saved), "responses_sha256": hashlib.sha256(part.read_bytes()).hexdigest(),
             "prompt_tokens": sum(r["prompt_tokens"] for r in saved), "tokens": sum(r["tokens"] for r in saved),
             "truncated": sum(r["finish"] == "length" for r in saved)}, indent=1))
        part.rename(a.out_dir / f"{mode}.jsonl")
        print("wrote", a.out_dir / f"{mode}.jsonl", flush=True)


if __name__ == "__main__":
    main()
