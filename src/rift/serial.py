"""Serial computation pilot: recurrence and intermediate-state supervision (research/SERIAL_COMPUTATION.md)."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import KINDS, make_groups, make_quads, rule_splits
from .model import Block, Predictor, expected_utility
from .semantics import M, N_VARS, PRIMS, TABLE

EVAL_SEED = 32_001  # new programs, not used by training, tuning or the audit
ARMS = {  # network, blocks, supervise intermediate states
    "A1": ("plain", 4, False), "A2": ("plain", 4, True), "A1d": ("plain", 8, False),
    "A3": ("loop", 2, False), "A4": ("loop", 2, True), "R": ("cell", 0, False),
}


def trace(rule: np.ndarray, prog: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, dict]:
    """States after each executed step (n, L, 4), the chain length per variable, and dependency flags."""
    n, length = prog.shape[:2]
    row, s, depth, out = np.arange(n), state.astype(np.int8).copy(), np.zeros((n, N_VARS), int), []
    written, raw, waw = np.zeros((n, N_VARS), bool), np.zeros(n, bool), np.zeros(n, bool)
    for t in range(length):
        dst, y, sym, z = prog[row, np.where(rule[:, 4] == 0, t, length - 1 - t)].T.astype(int)
        live, acc = dst >= 0, rule[:, 3] == 1
        v = TABLE[rule[row, sym], s[row, y], s[row, z]]
        v = np.where(acc, (s[row, dst] + v) % M, v)
        d = 1 + np.maximum(np.maximum(depth[row, y], depth[row, z]), np.where(acc, depth[row, dst], 0))
        raw |= live & (written[row, y] | written[row, z])
        waw |= live & written[row, dst]
        s[row[live], dst[live]], depth[row[live], dst[live]], written[row[live], dst[live]] = v[live], d[live], True
        out.append(s.copy())
    return np.stack(out, 1), {"depth": depth, "raw": raw, "waw": waw}


class Plain(Predictor):
    """The E1 network plus an optional read-out of the running state at each statement token."""

    def __init__(self, layers: int, traced: bool, d: int = 256):
        super().__init__(d, layers)
        self.trace_head = nn.Linear(d, N_VARS * M) if traced else None

    def tokens(self, state, rule, prog):
        s = self.value(state) + self.var.weight
        r = self.slot.weight + torch.cat([self.prim(rule[:, :3]), self.write(rule[:, 3:4]), self.order(rule[:, 4:5])], 1)
        q = prog + 1
        p = self.dst(q[..., 0]) + self.src1(q[..., 1]) + self.sym(q[..., 2]) + self.src2(q[..., 3]) + self.pos.weight[: prog.shape[1]]
        return torch.cat([s, r, p], 1)

    def forward(self, state, rule, prog):
        """Final-state logits (B, 4, 10) and, if traced, logits after each executed step (B, L, 4, 10)."""
        x = self.tokens(state, rule, prog)
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        final = self.head(x[:, :N_VARS])
        if self.trace_head is None:
            return final, None
        steps = self.trace_head(x[:, -prog.shape[1]:]).unflatten(-1, (N_VARS, M))
        # Statement tokens are in program order; put them in execution order.
        return final, torch.where(rule[:, 4].view(-1, 1, 1, 1) == 0, steps, steps.flip(1))


class Loop(Plain):
    """The same blocks applied once per statement; the state tokens after loop k are read as the state after step k."""

    def __init__(self, layers: int, traced: bool, d: int = 256):
        super().__init__(layers, False, d)

    def forward(self, state, rule, prog):
        x, out = self.tokens(state, rule, prog), []
        for _ in range(prog.shape[1]):
            for b in self.blocks:
                x = b(x)
            out.append(self.head(self.norm(x[:, :N_VARS])))
        return out[-1], torch.stack(out, 1)


class Cell(nn.Module):
    """Reference: fetch, operator lookup and order are given; only the update is learned."""

    def __init__(self, d: int = 256):
        super().__init__()
        self.value, self.prim, self.write = nn.Embedding(M, d), nn.Embedding(len(PRIMS), d), nn.Embedding(2, d)
        self.mlp = nn.Sequential(nn.Linear(5 * d, 4 * d), nn.GELU(), nn.Linear(4 * d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.LayerNorm(d))
        self.head = nn.Linear(d, M)

    def forward(self, state, rule, prog):
        h, row, length = self.value(state), torch.arange(len(state), device=state.device), prog.shape[1]
        out = []
        for t in range(length):
            dst, y, sym, z = prog[row, torch.where(rule[:, 4] == 0, t, length - 1 - t)].unbind(-1)
            live = (dst >= 0)[:, None]
            k = dst.clamp(min=0)
            new = self.mlp(torch.cat([self.prim(rule[row, sym]), self.write(rule[:, 3]), h[row, y], h[row, z], h[row, k]], -1))
            pick = F.one_hot(k, N_VARS).bool()[..., None] & live[:, None]
            h = torch.where(pick, new[:, None].to(h.dtype), h)
            out.append(self.head(h))
        return out[-1], torch.stack(out, 1)


def make(arm: str) -> nn.Module:
    kind, layers, traced = ARMS[arm]
    return Cell() if kind == "cell" else {"plain": Plain, "loop": Loop}[kind](layers, traced)


def loss_fn(net, arm: str, s: Tensor, c: Tensor, p: Tensor, steps: Tensor) -> Tensor:
    final, mid = net(s, c, p)
    ce = lambda x, y: F.cross_entropy(x.float().reshape(-1, M), y.reshape(-1))
    return ce(final, steps[:, -1]) + (ce(mid, steps) if ARMS[arm][2] else 0.0)


@torch.no_grad()
def logits(net: nn.Module, s: np.ndarray, c: np.ndarray, p: np.ndarray, batch: int = 16384) -> Tensor:
    dev = next(net.parameters()).device
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).long().to(dev)
    out = []
    for i in range(0, len(s), batch):
        with torch.autocast(dev.type, torch.bfloat16):
            out.append(net(t(s[i:i + batch]), t(c[i:i + batch]), t(p[i:i + batch]))[0].float())
    return torch.cat(out)


def evaluate(net: nn.Module, n: int = 40_000, per_kind: int = 2000) -> dict:
    net.eval()
    pool = rule_splits()["val"]
    g = make_groups([EVAL_SEED, 1], n, 1, 1, pool)
    rule, prog = g.rule[:, 0], g.prog[:, 0]
    steps, info = trace(rule, prog, g.state)
    ok = (logits(net, g.state, rule, prog).argmax(-1).cpu().numpy() == steps[:, -1]).all(-1)
    d, acc = info["depth"].max(1), rule[:, 3] == 1
    mean = lambda m: {"acc": float(ok[m].mean()), "n": int(m.sum())}
    out = {"deep_state_acc": mean(d >= 3), "state_acc": mean(d >= 0), "by_depth": {int(k): mean(d == k) for k in np.unique(d)},
           "by_dependency": {f"{'accumulate' if a else 'overwrite'}/{'raw' if r else 'no raw'}/{'waw' if w else 'no waw'}":
                             mean((acc == a) & (info["raw"] == r) & (info["waw"] == w)) for a in (False, True) for r in (False, True) for w in (False, True)}}
    q = make_quads(EVAL_SEED, per_kind, pool)
    k, row, u, deep = q.groups, np.arange(len(q.groups)), np.empty((len(q.groups), 2, 2)), np.zeros(len(q.groups), int)
    for i in range(2):
        for j in range(2):
            eu = expected_utility(logits(net, k.state, k.rule[:, j], k.prog[:, i])).cpu().numpy()
            u[:, i, j] = eu[row, q.target, q.goal]
            deep = np.maximum(deep, trace(k.rule[:, j], k.prog[:, i], k.state)[1]["depth"][row, q.target])
    both = ((u[:, 0] - u[:, 1]) * q.gap > 0).all(1)
    out["quad_both"] = float(both.mean())
    out["quad_both_by_kind"] = {name: float(both[k.kind == i].mean()) for i, name in enumerate(KINDS)}
    out["quad_both_deep"] = float(both[deep >= 3].mean())
    return out


def run(arm: str, seed: int, n: int, steps: int, out: Path, batch: int = 1024, lr: float = 1e-3, compile_: bool = True) -> dict:
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    data = make_groups([1_000 + seed, 1, 1], n, 1, 1, rule_splits()["train"])  # same programs as E1
    mid, _ = trace(data.rule[:, 0], data.prog[:, 0], data.state)
    if not (mid[:, -1] == data.final[:, 0, 0]).all():
        raise RuntimeError("trace disagrees with the oracle")
    t = lambda x: torch.from_numpy(x).long().to(dev)
    S, C, P, Y = t(data.state), t(data.rule[:, 0]), t(data.prog[:, 0]), t(mid)
    torch.manual_seed(seed)
    model = make(arm).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr, betas=(0.9, 0.98), weight_decay=0.01, fused=dev.type == "cuda")
    warm = max(1, min(1000, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(i / steps, 1))) + 0.01))
    net = torch.compile(model) if compile_ else model
    gen, per_epoch, t0, log = torch.Generator(dev), n // batch, time.time(), []
    model.train()
    for step in range(steps):
        if step % per_epoch == 0:
            order = torch.randperm(n, generator=gen.manual_seed(seed * 100_003 + step // per_epoch), device=dev)
        i = order[(k := step % per_epoch) * batch:(k + 1) * batch]
        with torch.autocast(dev.type, torch.bfloat16):
            loss = loss_fn(net, arm, S[i], C[i], P[i], Y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % 1000 == 0:
            log.append((step + 1, round(loss.item(), 4), round(time.time() - t0, 1)))
            print(arm, seed, *log[-1], flush=True)
            if not math.isfinite(log[-1][1]):
                raise RuntimeError("loss is not finite")
    res = {"config": {"arm": arm, "seed": seed, "n": n, "steps": steps, "batch": batch, "lr": lr}, "log": log,
           "train_seconds": round(time.time() - t0, 1), "params": sum(p.numel() for p in model.parameters()),
           "data_digest": data.digest(), "metrics": evaluate(model)}
    torch.save(model.state_dict(), out / "model.pt")
    (out / "result.json").write_text(json.dumps(res, indent=1))
    return res


def evaluate_saved(src: Path, out: Path) -> dict:
    """Score a finished E1-style run (same network as A1) with this pilot's evaluation."""
    old = json.loads((src / "result.json").read_text())
    if old["config"]["arm"] != "E1":
        raise ValueError(f"{src} is not an E1 run")
    model = Plain(old["config"]["layers"], False).to("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(src / "model.pt", weights_only=True))
    res = {"config": {"arm": "A1", "source": src.name} | {k: old["config"][k] for k in ("seed", "n", "steps", "batch", "lr")},
           "train_seconds": old["train_seconds"], "params": old["params"], "data_digest": old["data"]["digest"], "metrics": evaluate(model)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=2**18)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reuse", type=Path, help="score this finished E1 run instead of training")
    a = ap.parse_args()
    r = evaluate_saved(a.reuse, a.out) if a.reuse else run(a.arm, a.seed, a.n, a.steps, a.out)
    print(json.dumps({k: r[k] for k in ("config", "params", "train_seconds")} | {
        "deep": r["metrics"]["deep_state_acc"], "all": r["metrics"]["state_acc"], "quad": r["metrics"]["quad_both"]}))
