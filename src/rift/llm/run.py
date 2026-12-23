"""Query a model with vLLM (offline, greedy). Answers are never shown to the model."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .items import requests

MAX_TOKENS = {"direct": 8, "reason": 1536}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--mode", choices=MAX_TOKENS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N items of a shuffled order, for smoke tests")
    ap.add_argument("--gpus", type=int, default=1)
    a = ap.parse_args()
    if a.out.exists():
        print("already done:", a.out)
        return
    from vllm import LLM, SamplingParams, __version__

    items = [json.loads(x) for x in a.items.read_text().splitlines()]
    if a.limit:
        items = items[:: max(1, len(items) // a.limit)][: a.limit]
    reqs = list(requests(items, a.mode))
    t = time.time()
    llm = LLM(a.model, tensor_parallel_size=a.gpus, max_model_len=4096, gpu_memory_utilization=0.9, seed=0)
    load = time.time() - t
    kw = {"enable_thinking": False} if "Qwen3" in a.model else {}
    outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in reqs],
                    SamplingParams(temperature=0, max_tokens=MAX_TOKENS[a.mode]), chat_template_kwargs=kw)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r, o in zip(reqs, outs, strict=True):
            c = o.outputs[0]
            f.write(json.dumps({k: r[k] for k in ("id", "side", "surface", "rules")} |
                               {"text": c.text, "finish": c.finish_reason, "tokens": len(c.token_ids)}) + "\n")
    a.out.with_suffix(".meta.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(a).items()}, "vllm": __version__, "requests": len(reqs),
         "load_seconds": round(load, 1), "total_seconds": round(time.time() - t, 1)}, indent=1))
    tmp.rename(a.out)


if __name__ == "__main__":
    main()
