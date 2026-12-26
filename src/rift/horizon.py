"""Longer programs: train on 2-8 statements, test up to 16 (research/LONG_HORIZON.md)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import KINDS, make_groups, make_quads, rule_splits
from .model import Block, Predictor, expected_utility
from .semantics import M, N_VARS
from .serial import trace

TRAIN_LENGTHS, TEST_LENGTHS, MAX_LEN = range(2, 9), (4, 8, 12, 16), 16
CLIP = max(TRAIN_LENGTHS) - 1  # largest distance between statements seen in training
PER_STEP = 2                   # blocks applied per statement
ARMS = {"U": (False, False), "US": (False, True), "T": (True, False), "TS": (True, True)}  # tied weights, state labels
EVAL_SEEDS = {"val": 41_001, "test": 42_001}


def autocast(dev: torch.device):
    """bfloat16, unless RIFT_FP32=1 (processors without bfloat16 only emulate it, slowly)."""
    return torch.autocast(dev.type, torch.bfloat16, enabled=os.environ.get("RIFT_FP32") != "1")


class RelBlock(Block):
    """Block with an optional learned bias per head on the clipped distance between two statements."""

    def __init__(self, d: int, heads: int, relative: bool):
        super().__init__(d, heads)
        self.bias = nn.Parameter(torch.zeros(2 * CLIP + 2, heads)) if relative else None

    def forward(self, x: Tensor, dist: Tensor) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        mask = None if self.bias is None else self.bias[dist].permute(2, 0, 1)[None].to(q.dtype)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, mask).transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.n2(x))


class Net(nn.Module):
    """PER_STEP blocks per statement: one shared set looped, or a separate set for each of 8 steps.

    Both read the state after step k from the state tokens after k * PER_STEP blocks. The tied network
    stops after as many loops as there are statements. The untied one always applies all its blocks.
    """

    def __init__(self, tied: bool, positions: str = "rel", d: int = 256, heads: int = 8):
        super().__init__()
        if positions not in ("rel", "rand"):
            raise ValueError(positions)
        self.tied, self.positions = tied, positions
        self.embed = Predictor(d, 0, heads, MAX_LEN)
        self.ends = nn.Embedding(2, d)
        nn.init.normal_(self.ends.weight, std=0.02 * 16 / d**0.5)
        if positions == "rel":
            self.embed.pos = None
        self.blocks = nn.ModuleList(RelBlock(d, heads, positions == "rel")
                                    for _ in range(PER_STEP * (1 if tied else max(TRAIN_LENGTHS))))

    def tokens(self, state: Tensor, rule: Tensor, prog: Tensor) -> Tensor:
        e, length = self.embed, prog.shape[1]
        s = e.value(state) + e.var.weight
        r = e.slot.weight + torch.cat([e.prim(rule[:, :3]), e.write(rule[:, 3:4]), e.order(rule[:, 4:5])], 1)
        q, i = prog + 1, torch.arange(length, device=prog.device)
        p = e.dst(q[..., 0]) + e.src1(q[..., 1]) + e.sym(q[..., 2]) + e.src2(q[..., 3])
        p = p + (i == 0)[:, None] * self.ends.weight[0] + (i == length - 1)[:, None] * self.ends.weight[1]
        if self.positions == "rand":  # increasing positions drawn from 16 in training, evenly spread in evaluation
            if self.training:
                at = torch.rand(len(prog), MAX_LEN, device=prog.device).topk(length, 1).indices.sort(1).values
            else:
                at = (i * (MAX_LEN - 1)) // max(length - 1, 1)
            p = p + e.pos(at)
        return torch.cat([s, r, p], 1)

    def distances(self, length: int, device) -> Tensor:
        """Index into the bias table: 0 unless both tokens are statements."""
        i, t = torch.arange(length, device=device), N_VARS + 5
        out = torch.zeros(t + length, t + length, dtype=torch.long, device=device)
        out[t:, t:] = (i[None] - i[:, None]).clamp(-CLIP, CLIP) + CLIP + 1
        return out

    def forward(self, state: Tensor, rule: Tensor, prog: Tensor, loops: int | None = None) -> tuple[Tensor, Tensor]:
        """Final-state logits (B, 4, 10) and logits after each step that has its own read-out (B, K, 4, 10)."""
        x, dist, out = self.tokens(state, rule, prog), self.distances(prog.shape[1], prog.device), []
        steps = (loops or prog.shape[1]) if self.tied else max(TRAIN_LENGTHS)
        read = lambda h: self.embed.head(self.embed.norm(h[:, :N_VARS]))
        for k in range(steps):
            for b in self.blocks if self.tied else self.blocks[k * PER_STEP:(k + 1) * PER_STEP]:
                x = b(x, dist)
            if k < prog.shape[1]:
                out.append(read(x))
        return read(x), torch.stack(out, 1)


def loss_fn(net, labels: bool, s: Tensor, c: Tensor, p: Tensor, steps: Tensor) -> Tensor:
    final, mid = net(s, c, p)
    ce = lambda x, y: F.cross_entropy(x.float().reshape(-1, M), y.reshape(-1))
    return ce(final, steps[:, -1]) + (ce(mid, steps) if labels else 0.0)


@torch.no_grad()
def predict(net: nn.Module, s, c, p, loops: int | None = None, batch: int = 4096) -> tuple[Tensor, np.ndarray]:
    """Final logits and the predicted state after each step."""
    dev = next(net.parameters()).device
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).long().to(dev)
    fin, mid = [], []
    for i in range(0, len(s), batch):
        with autocast(dev):
            a, b = net(t(s[i:i + batch]), t(c[i:i + batch]), t(p[i:i + batch]), loops)
        fin.append(a.float()); mid.append(b.argmax(-1).cpu().numpy())
    return torch.cat(fin), np.concatenate(mid)


def evaluate(net: Net, split: str = "val", n: int = 20_000, per_kind: int = 1000) -> dict:
    net.eval()
    pool, seed, out = rule_splits()[split], EVAL_SEEDS[split], {}
    for length in TEST_LENGTHS:
        g = make_groups([seed, length], n, 1, 1, pool, length)
        rule, prog = g.rule[:, 0], g.prog[:, 0]
        steps, info = trace(rule, prog, g.state)
        fin, mid = predict(net, g.state, rule, prog)
        good = fin.argmax(-1).cpu().numpy() == steps[:, -1]
        ok, d, acc = good.all(-1), info["depth"].max(1), rule[:, 3] == 1
        mean = lambda m: {"acc": float(ok[m].mean()), "n": int(m.sum())}
        r = {"state_acc": float(ok.mean()), "value_acc": float(good.mean()),
             "overwrite": mean(~acc), "accumulate": mean(acc), "by_depth": {int(k): mean(d == k) for k in np.unique(d)},
             "after_step": [float((mid[:, k] == steps[:, k]).all(-1).mean()) for k in range(mid.shape[1])]}
        if net.tied and length > max(TRAIN_LENGTHS):
            few = predict(net, g.state, rule, prog, max(TRAIN_LENGTHS))[0].argmax(-1).cpu().numpy()
            r["state_acc_8_loops"] = float((few == steps[:, -1]).all(-1).mean())
        q = make_quads(seed + length, per_kind, pool, length)
        k, row, u = q.groups, np.arange(len(q.groups)), np.empty((len(q.groups), 2, 2))
        for i in range(2):
            for j in range(2):
                u[:, i, j] = expected_utility(predict(net, k.state, k.rule[:, j], k.prog[:, i])[0]).cpu().numpy()[row, q.target, q.goal]
        both = ((u[:, 0] - u[:, 1]) * q.gap > 0).all(1)
        r["quad_both"] = float(both.mean())
        r["quad_both_by_kind"] = {name: float(both[k.kind == i].mean()) for i, name in enumerate(KINDS)}
        out[length] = r
    return out


def run(arm: str, seed: int, out: Path, positions: str = "rel", n: int = 2**20, steps: int = 16_000, batch: int = 1024,
        lr: float = 1e-3, split: str = "val", compile_: bool = True, net=None, loss=None) -> dict:
    """`net` and `loss` train another network (rift.transition) on the same batches; `arm` is then only its name."""
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    tied, labels = ARMS.get(arm, (None, None))
    loss = loss or (lambda m, *x: loss_fn(m, labels, *x))
    data, h, lengths = {}, hashlib.sha256(), list(TRAIN_LENGTHS)
    for length in lengths:
        g = make_groups([50_000 + seed, length], n // len(lengths), 1, 1, rule_splits()["train"], length)
        h.update(g.digest().encode())
        mid = trace(g.rule[:, 0], g.prog[:, 0], g.state)[0]
        if not (mid[:, -1] == g.final[:, 0, 0]).all():
            raise RuntimeError("trace disagrees with the oracle")
        data[length] = [torch.from_numpy(x).to(dev) for x in (g.state, g.rule[:, 0], g.prog[:, 0], mid)]
    torch.manual_seed(seed)
    model = (net() if net else Net(tied, positions)).to(dev)
    decay = [p for k, p in model.named_parameters() if not k.endswith("bias")]
    rest = [p for k, p in model.named_parameters() if k.endswith("bias")]
    opt = torch.optim.AdamW([{"params": decay}, {"params": rest, "weight_decay": 0.0}], lr, betas=(0.9, 0.98),
                            weight_decay=0.01, fused=dev.type == "cuda")
    warm = max(1, min(1000, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(i / steps, 1))) + 0.01))
    if compile_ and dev.type == "cuda":  # one compiled block per module, reused across lengths
        for b in model.blocks:
            b.compile(dynamic=True)
    # The same batches, in the same order, for every arm: one length per batch, each length once per cycle.
    pick, t0, log, order = np.random.default_rng([seed, 7]), time.time(), [], {}
    used, cycle = dict.fromkeys(lengths, 0), []
    model.train()
    for step in range(steps):
        cycle = cycle or pick.permutation(lengths).tolist()
        length = cycle.pop()
        size = len(data[length][0])
        per_epoch = size // batch
        epoch, k = divmod(used[length], per_epoch)
        if k == 0:
            order[length] = torch.from_numpy(np.random.default_rng([seed, length, epoch]).permutation(size)).to(dev)
        used[length] += 1
        i = order[length][k * batch:(k + 1) * batch]
        with autocast(dev):
            value = loss(model, *(x[i].long() for x in data[length]))
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % 1000 == 0:
            log.append((step + 1, length, round(value.item(), 4), round(time.time() - t0, 1)))
            print(arm, positions, seed, *log[-1], flush=True)
            if not math.isfinite(log[-1][2]):
                raise RuntimeError("loss is not finite")
    seconds = round(time.time() - t0, 1)
    res = {"config": {"arm": arm, "seed": seed, "positions": positions, "n": n, "steps": steps, "batch": batch, "lr": lr, "split": split,
                      "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu", "fp32": os.environ.get("RIFT_FP32") == "1"},
           "log": log, "train_seconds": seconds, "params": sum(p.numel() for p in model.parameters()),
           "data_digest": h.hexdigest()[:16], "metrics": evaluate(model, split)}
    torch.save(model.state_dict(), out / "model.pt")
    tmp = out / "result.tmp"
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, out / "result.json")
    return json.loads((out / "result.json").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--positions", choices=("rel", "rand"), default="rel")
    ap.add_argument("--n", type=int, default=2**20)
    ap.add_argument("--steps", type=int, default=16_000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--split", choices=EVAL_SEEDS, default="val")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r = run(a.arm, a.seed, a.out, a.positions, a.n, a.steps, lr=a.lr, split=a.split)
    print(json.dumps({"config": r["config"], "params": r["params"], "seconds": r["train_seconds"],
                      "by_length": {k: [v["state_acc"], v["quad_both"]] for k, v in r["metrics"].items()}}))
