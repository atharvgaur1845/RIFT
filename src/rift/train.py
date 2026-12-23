"""Train one arm of the falsification experiment (research/HYPOTHESES.md)."""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import make_groups, rule_splits
from .evaluate import build, evaluate
from .model import Predictor, expected_utility
from .semantics import M

# (interventions per state, rule systems per state)
ARMS = {"E0": (1, 1), "E1": (1, 1), "E2": (4, 1), "E3": (2, 2), "E4": (2, 2), "E5": (2, 2)}


def rank_loss(u: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Hinge with a utility-gap margin over same-state pairs. u, true: (n, A, ...)."""
    i, j = torch.triu_indices(u.shape[1], u.shape[1], 1, device=u.device)
    gap, pred = true[:, i] - true[:, j], u[:, i] - u[:, j]
    return (F.relu(gap.abs() - pred * gap.sign()) * (gap != 0)).sum() / (gap != 0).sum().clamp(min=1)


def interaction_loss(u: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Match the rule-by-intervention double difference. u, true: (n, 2, 2, ...)."""
    dd = lambda x: (x[:, 0, 0] - x[:, 1, 0]) - (x[:, 0, 1] - x[:, 1, 1])
    return F.smooth_l1_loss(dd(u), dd(true), beta=0.1)


def true_utility(final: torch.Tensor) -> torch.Tensor:
    """(..., 4) -> (..., 4, 10): utility for every target and goal, scaled to [-1, 0]."""
    goals = torch.arange(M, device=final.device)
    return -(final[..., None] - goals).abs().float() / (M - 1)


def loss_fn(model, arm, weight, state, prog, rule, final, gen):
    n, a, r = final.shape[:3]
    ex = lambda x, *d: x.expand(n, a, r, *d).reshape(n * a * r, *d)
    s = ex(state[:, None, None], 4)
    p = ex(prog[:, :, None], *prog.shape[2:])
    c = ex(rule[:, None], 5)
    if arm == "E5":
        dev = final.device
        tg = torch.randint(4, (n,), generator=gen, device=dev)
        go = torch.randint(M, (n,), generator=gen, device=dev)
        u = model(s, c, p, ex(tg[:, None, None]), ex(go[:, None, None])).float().view(n, a, r)
        true = true_utility(final)[torch.arange(n, device=dev), :, :, tg, go]
        return F.smooth_l1_loss(u, true, beta=0.1) + weight * interaction_loss(u, true)
    logits = model(s, c, p).float()
    loss = F.cross_entropy(logits.reshape(-1, M), final.reshape(-1))
    if arm in ("E2", "E4"):
        u = expected_utility(logits).view(n, a, r, 4, M)
        true = true_utility(final)
        loss = loss + weight * (rank_loss if arm == "E2" else interaction_loss)(u, true)
    return loss


def run(cfg: argparse.Namespace) -> dict:
    out = Path(cfg.out)
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    a, r = ARMS[cfg.arm]
    per = a * r
    if cfg.n % per or cfg.batch % per:
        raise ValueError(f"n and batch must be divisible by {per}")
    pool = rule_splits()["train"]
    data = make_groups([1_000 + cfg.seed, a, r], cfg.n // per, a, r, pool)
    if len(data) != cfg.n // per:
        raise RuntimeError("a training rule system has no neighbour in the pool; budgets would differ")
    t = lambda x: torch.from_numpy(x).long().to(dev)
    S, P, C, Y = t(data.state), t(data.prog), t(data.rule), t(data.final)

    torch.manual_seed(cfg.seed)
    model = Predictor(cfg.d, cfg.layers, mask_rules=cfg.arm == "E0", direct=cfg.arm == "E5").to(dev)
    opt = torch.optim.AdamW(model.parameters(), cfg.lr, betas=(0.9, 0.98), weight_decay=cfg.wd, fused=dev.type == "cuda")
    warm = min(1000, cfg.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(i / cfg.steps, 1))) + 0.01))
    step, ckpt = 0, out / "ckpt.pt"
    if ckpt.exists():
        z = torch.load(ckpt, map_location=dev, weights_only=True)
        model.load_state_dict(z["model"]); opt.load_state_dict(z["opt"]); sched.load_state_dict(z["sched"])
        step = z["step"]
    net = torch.compile(model) if cfg.compile else model
    gen = torch.Generator(dev)
    n, bs, t0, log = len(S), cfg.batch // per, time.time(), []
    per_epoch = n // bs
    order, epoch = None, -1
    model.train()
    while step < cfg.steps:
        if step // per_epoch != epoch:  # order depends only on seed and epoch, so restarts are exact
            epoch = step // per_epoch
            order = torch.randperm(n, generator=gen.manual_seed(cfg.seed * 100_003 + epoch), device=dev)
        i = order[(k := step % per_epoch) * bs:(k + 1) * bs]
        gen.manual_seed(cfg.seed * 1_000_003 + step)
        with torch.autocast(dev.type, torch.bfloat16):
            loss = loss_fn(net, cfg.arm, cfg.weight, S[i], P[i], C[i], Y[i], gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        step += 1
        if step % 1000 == 0:
            log.append((step, round(loss.item(), 4), round(time.time() - t0, 1)))
            print(cfg.arm, cfg.seed, *log[-1], flush=True)
            if not math.isfinite(log[-1][1]):
                raise RuntimeError("loss is not finite")
        if step % 5000 == 0 and step < cfg.steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, ckpt)
    train_s = time.time() - t0
    metrics, raw = evaluate(model, build(cfg.split, cfg.per_kind, cfg.n_eval), cfg.iid_only)
    sh = lambda *x: subprocess.run(x, capture_output=True, text=True).stdout.strip()
    res = {
        "config": vars(cfg), "metrics": metrics, "log": log, "train_seconds": round(train_s, 1),
        "params": sum(p.numel() for p in model.parameters()),
        "data": {"digest": data.digest(), "executions": int(Y[..., 0].numel()), "distinct_states": n},
        "machine": {"host": platform.node(), "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None},
        "git": {"commit": sh("git", "rev-parse", "HEAD"), "dirty": bool(sh("git", "status", "--porcelain", "--", "src"))},
    }
    if raw:
        np.savez_compressed(out / "quads.npz", **raw)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "result.json").write_text(json.dumps(res, indent=1))
    ckpt.unlink(missing_ok=True)
    return res


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=2**20, help="executed transitions")
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--weight", type=float, default=0.0, help="auxiliary loss weight")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--iid-only", action="store_true")
    ap.add_argument("--per-kind", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=20_000)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", required=True)
    return ap


if __name__ == "__main__":
    print(json.dumps(run(parser().parse_args())["metrics"], indent=1))
