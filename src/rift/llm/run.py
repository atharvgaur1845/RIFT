"""Query a model with vLLM (offline, greedy). Answers are never shown to the model."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .analyse import parse
from .items import requests

MAX_TOKENS = {"direct": 8, "reason": 1536}
SMOKE_ITEMS = 24
MAX_UNPARSED = 0.25


def ask(llm, params, reqs: list[dict], thinking_switch: bool) -> list[dict]:
    kw = {"enable_thinking": False} if thinking_switch else {}
    outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in reqs], params, chat_template_kwargs=kw)
    return [{k: r[k] for k in ("id", "side", "surface", "rules", "template")} |
            {"text": o.outputs[0].text, "finish": o.outputs[0].finish_reason, "tokens": len(o.outputs[0].token_ids)}
            for r, o in zip(reqs, outs, strict=True)]


def smoke(llm, params, items: list[dict], thinking_switch: bool) -> None:
    """Stop early if answers cannot be read. Looks at format only, never at correctness."""
    sub = items[:: max(1, len(items) // SMOKE_ITEMS)][:SMOKE_ITEMS]
    rows = ask(llm, params, list(requests(sub, "reason")), thinking_switch)
    bad = sum(parse(r["text"], "reason")["answer"] is None for r in rows) / len(rows)
    print(f"smoke: {len(rows)} responses, {bad:.1%} unparsed\n{rows[0]['text'][-600:]}", flush=True)
    if bad > MAX_UNPARSED:
        sys.exit("smoke test failed: too many unparsed answers")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--modes", choices=MAX_TOKENS, nargs="+", default=list(MAX_TOKENS))
    ap.add_argument("--out-dir", type=Path, required=True, help="writes <mode>.jsonl; finished modes are skipped")
    ap.add_argument("--smoke", action="store_true", help="check answer format on a few items first")
    ap.add_argument("--gpus", type=int, default=1)
    a = ap.parse_args()
    todo = [m for m in a.modes if not (a.out_dir / f"{m}.jsonl").exists()]
    if not todo:
        print("already done:", a.out_dir)
        return
    # The default top-k/top-p sampler is compiled on first use, and the cluster has no working compiler set up for it.
    # Greedy decoding never uses it, but vLLM runs it once at start-up.
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from vllm import LLM, SamplingParams, __version__

    items = [json.loads(x) for x in a.items.read_text().splitlines()]
    params = {m: SamplingParams(temperature=0, max_tokens=n) for m, n in MAX_TOKENS.items()}
    qwen3 = "Qwen3" in a.model
    t = time.time()
    # Eager mode: torch.compile calls nvcc, which is not set up on the cluster.
    llm = LLM(a.model, tensor_parallel_size=a.gpus, max_model_len=4096, gpu_memory_utilization=0.9, seed=0,
              enforce_eager=True)
    load = time.time() - t
    if a.smoke:
        smoke(llm, params["reason"], items, qwen3)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for mode in todo:
        t = time.time()
        rows = ask(llm, params[mode], list(requests(items, mode)), qwen3)
        out = a.out_dir / f"{mode}.jsonl"
        tmp = out.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        out.with_suffix(".meta.json").write_text(json.dumps(
            {"args": {k: str(v) for k, v in vars(a).items()}, "mode": mode, "vllm": __version__, "requests": len(rows),
             "load_seconds": round(load, 1), "generate_seconds": round(time.time() - t, 1)}, indent=1))
        tmp.rename(out)
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
