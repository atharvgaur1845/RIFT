"""Three networks for hidden rules that differ only in what lasts through a rollout (research/BELIEF_EXPERIMENT.md).

none:   nothing but the state. Every step is judged from the shown examples alone.
memory: a learned vector per symbol, updated after every observed (or imagined) result.
commit: a code per symbol, drawn once from the examples and kept. The examples are not seen again.

All are trained on the likelihood of observed results; none is told the true operators. All receive the operands of the
current statement: fetching them was already learned perfectly (research/DIAGNOSTIC_EXPERIMENTS.md).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import uncertain as U
from .model import Block

KEEPS = ("none", "memory", "commit")
FIXES = ("plain", "more", "split")  # for `commit` only: 16 codes, 64 codes, 16 codes with unused ones restarted
TRAIN_LENGTHS = tuple(range(2, 9))
CODES = 16  # more than the 12 operators, so the number of operators is not given away
MORE = 64  # codes for the `more` repair
M, S = U.M, U.S
SCORED = 20_000  # trajectories for the held-out likelihood


class Net(nn.Module):
    def __init__(self, keep: str, d: int = 128, heads: int = 4, layers: int = 2, codes: int = CODES):
        super().__init__()
        if keep not in KEEPS:
            raise ValueError(keep)
        self.keep, self.n_codes = keep, codes
        e = lambda n: nn.Embedding(n, d)
        self.a, self.b, self.old, self.write = e(M), e(M), e(M), e(2)
        self.ea, self.eb, self.er = e(M + 1), e(M + 1), e(M + 1)  # index 0: no example
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, M)
        self.first = nn.Parameter(torch.zeros(d))
        if keep == "memory":
            self.new = e(M)
            self.mix = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.cell = nn.GRUCell(d, d)
        if keep == "commit":
            self.code = e(codes)
            self.enc, self.enc_norm = nn.ModuleList(Block(d, heads) for _ in range(layers)), nn.LayerNorm(d)
            self.enc_head = nn.Linear(d, codes)
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.1)

    def examples(self, ex: Tensor) -> Tensor:
        q = ex + 1
        return self.ea(q[..., 0]) + self.eb(q[..., 1]) + self.er(q[..., 2])

    def _read(self, x: Tensor) -> Tensor:
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x[:, 0]))

    def predict(self, a: Tensor, b: Tensor, old: Tensor, write: Tensor, ex: Tensor, mem: Tensor) -> Tensor:
        """Logits (N, 10) of the value written now. ex (N, 4, 3) are the examples of the current symbol, mem (N, d) its memory."""
        op = torch.stack([self.a(a), self.b(b), self.old(old), self.write(write), mem], 1)
        return self._read(torch.cat([op, self.examples(ex)], 1))

    def update(self, mem: Tensor, a: Tensor, b: Tensor, old: Tensor, write: Tensor, new: Tensor) -> Tensor:
        return self.cell(self.mix(self.a(a) + self.b(b) + self.old(old) + self.write(write) + self.new(new)), mem)

    def codes(self, ex: Tensor) -> Tensor:
        """Log-probability (N, codes) of each code given the examples of one symbol."""
        x = torch.cat([self.first.expand(len(ex), 1, -1), self.examples(ex)], 1)
        for b in self.enc:
            x = b(x)
        return self.enc_head(self.enc_norm(x[:, 0])).float().log_softmax(-1)

    def table(self) -> Tensor:
        """Log-probabilities (codes, 2, 10, 10, 10, 10) of the new value for every code, write mode, a, b and old value."""
        g = torch.cartesian_prod(*(torch.arange(n, device=self.first.device) for n in (self.n_codes, 2, M, M, M)))
        z, w, a, b, old = g.T
        x = torch.stack([self.a(a), self.b(b), self.old(old), self.write(w), self.code(z)], 1)
        return self._read(x).float().log_softmax(-1).view(self.n_codes, 2, M, M, M, M)


def batch(seed: int, step: int, size: int) -> tuple[np.ndarray, ...]:
    """Fresh trajectories: operands a, b, old value, written value, symbol (B, L); write mode (B,); examples (B, S, 4, 3)."""
    rng = np.random.default_rng([700_000 + seed, step])
    length = int(rng.choice(TRAIN_LENGTHS))
    return trajectories(rng, size, length, rng.choice(U.EXAMPLES, size))


def trajectories(rng, n: int, length: int, examples: np.ndarray) -> tuple[np.ndarray, ...]:
    row, truth = np.arange(n), rng.integers(0, U.K, (n, S))
    ab = rng.integers(0, M, (n, S, U.MAX_EX, 2))
    ex = np.concatenate([ab, U.TABLE[truth[..., None], ab[..., 0], ab[..., 1]][..., None]], -1)
    ex = np.where(np.arange(U.MAX_EX)[None, None, :, None] < examples[:, None, None, None], ex, -1)
    s, write, out = rng.integers(0, M, (n, U.V)), rng.integers(0, 2, n), []
    prog = rng.integers(0, [U.V, U.V, S, U.V], (n, length, 4))
    for t in range(length):
        d, y, sym, z = prog[:, t].T
        a, b, old = s[row, y], s[row, z], s[row, d]
        new = (U.TABLE[truth[row, sym], a, b] + write * old) % M
        s[row, d] = new
        out.append((a, b, old, new, sym))
    return (*(np.stack(x, 1) for x in zip(*out)), write, ex)


def likelihood(net: Net, a: Tensor, b: Tensor, old: Tensor, new: Tensor, sym: Tensor, write: Tensor, ex: Tensor) -> Tensor:
    """Mean negative log-likelihood per observed result. The true result, never the network's own, is what it goes on from."""
    n, length = a.shape
    row = torch.arange(n, device=a.device)
    if net.keep == "commit":
        z, w = net.n_codes, write[:, None].expand(n, length)
        step = net.table()[:, w, a, b, old, new]  # (codes, n, L)
        per = step.new_zeros(z, n, S).scatter_add_(2, sym.expand(z, n, length), step)
        prior = net.codes(ex.flatten(0, 1)).view(n, S, z)
        return -(prior + per.permute(1, 2, 0)).logsumexp(-1).sum() / (n * length)
    if net.keep == "none":
        r = row[:, None].expand(n, length)
        flat = lambda x: x.reshape(n * length, *x.shape[2:])
        logits = net.predict(flat(a), flat(b), flat(old), write.repeat_interleave(length), flat(ex[r, sym]), net.first.expand(n * length, -1))
        return F.cross_entropy(logits.float(), new.reshape(-1))
    mem, total = net.first.expand(n, S, -1), 0.0
    for t in range(length):
        i = sym[:, t]
        now = mem[row, i]
        logits = net.predict(a[:, t], b[:, t], old[:, t], write, ex[row, i], now)
        total = total + F.cross_entropy(logits.float(), new[:, t])
        now = net.update(now, a[:, t], b[:, t], old[:, t], write, new[:, t])
        mem = torch.where(F.one_hot(i, S).bool()[..., None], now[:, None], mem)
    return total / length


def exact_likelihood(a, b, old, new, sym, write, ex, remember: bool) -> float:
    """The lowest value `likelihood` can reach, with or without use of the results seen earlier in the trajectory."""
    ok, row, total = U.consistent(ex), np.arange(len(a)), 0.0
    for t in range(a.shape[1]):
        i = sym[:, t]
        fits = U.TABLE[:, a[:, t], b[:, t]].T == ((new[:, t] - write * old[:, t]) % M)[:, None]
        now = ok[row, i]
        total -= np.log((now & fits).sum(-1) / now.sum(-1)).mean()
        if remember:
            ok[row, i] = now & fits
    return total / a.shape[1]


def tensors(x, dev) -> list[Tensor]:
    return [torch.as_tensor(np.asarray(v), dtype=torch.long, device=dev) for v in x]


@torch.no_grad()
def split(net: Net, opt: torch.optim.Optimizer, ex: Tensor, noise: float = 0.1) -> int:
    """Turns each unused code into a perturbed copy of the most used one, sharing its probability. Returns how many moved."""
    share, even, moved = net.codes(ex.flatten(0, 1)).exp().mean(0), 1 / net.n_codes, 0
    rows = (net.code.weight, net.enc_head.weight, net.enc_head.bias)
    for z in (share < 0.1 * even).nonzero().flatten().tolist():
        top = int(share.argmax())
        if share[top] <= 2 * even:
            break
        net.enc_head.bias[top] -= math.log(2)
        for p in rows:
            p[z] = p[top]
            for v in opt.state.get(p, {}).values():
                if v.shape == p.shape:
                    v[z] = v[top]
        for p in rows[:2]:
            p[z] += noise * p[top].std() * torch.randn_like(p[top])
        share[top] /= 2
        share[z] = share[top]
        moved += 1
    return moved


def train(keep: str, seed: int, steps: int, size: int, lr: float, fix: str = "plain") -> tuple[Net, dict]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    net = Net(keep, codes=MORE if fix == "more" else CODES).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr, betas=(0.9, 0.98), weight_decay=0.01)
    warm = max(1, min(1000, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(i / steps, 1))) + 0.01))
    log, t0, recent, moved = [], time.time(), [], []
    for step in range(steps):
        data = tensors(batch(seed, step, size), dev)
        if fix == "split" and step % 500 == 0 and 1000 <= step <= steps // 2:
            moved.append((step, split(net, opt, data[-1])))
        loss = likelihood(net, *data)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        recent.append(loss.item())
        if (step + 1) % 500 == 0 or step + 1 == steps:
            log.append((step + 1, round(float(np.mean(recent)), 4), round(time.time() - t0, 1)))
            recent = []
            print(keep, seed, *log[-1], flush=True)
            if not math.isfinite(log[-1][1]):
                raise RuntimeError("loss is not finite")
    return net.eval(), {"log": log, "moved": moved, "seconds": round(time.time() - t0, 1), "params": sum(p.numel() for p in net.parameters())}


@torch.no_grad()
def imagine(net: Net, it: U.Items, rng, draws: int, likeliest: bool = False) -> tuple[np.ndarray, float]:
    """Rolls every candidate out on the network's own results. Returns mean utility (n, C) and the share of rollouts that
    at least one rule set can explain, given the examples. Candidates of one draw share their random numbers."""
    dev, n, length = net.first.device, len(it), it.prog.shape[1]
    rows = draws * n * U.C
    prog = torch.as_tensor(it.branches(), dtype=torch.long, device=dev)[None].expand(draws, -1, -1, -1, -1).reshape(rows, length, 4)
    spread = lambda x: torch.as_tensor(x, dtype=torch.long, device=dev)[None, :, None].expand(draws, n, U.C, *x.shape[1:]).reshape(rows, *x.shape[1:])
    s, write, ex, row = spread(it.state).clone(), spread(it.write), spread(it.ex), torch.arange(rows, device=dev)
    noise = lambda *k: torch.as_tensor(rng.random((draws, n, 1, *k)), dtype=torch.float32, device=dev).expand(draws, n, U.C, *k).reshape(rows, *k)
    choose = lambda logp, u: (logp.exp().cumsum(-1) < u[..., None]).sum(-1).clamp(max=logp.shape[-1] - 1)
    if net.keep == "commit":
        table, prior = net.table(), spread_codes(net, it, draws, dev)
        z = prior.argmax(-1) if likeliest else choose(prior, noise(S))
    mem = net.first.expand(rows, S, -1).clone()
    fits, every = torch.as_tensor(U.consistent(it.ex), device=dev)[None, :, None].expand(draws, n, U.C, S, U.K).reshape(rows, S, U.K).clone(), torch.as_tensor(U.TABLE, dtype=torch.long, device=dev)
    for t in range(length):
        d, y, i, x = prog[:, t].T
        a, b, old = s[row, y], s[row, x], s[row, d]
        if net.keep == "commit":
            logp = table[z[row, i], write, a, b, old]
        else:
            logp = net.predict(a, b, old, write, ex[row, i], mem[row, i]).float().log_softmax(-1)
        new = logp.argmax(-1) if likeliest else choose(logp, noise())
        if net.keep == "memory":
            mem[row, i] = net.update(mem[row, i], a, b, old, write, new)
        fits[row, i] &= every[:, a, b].T == ((new - write * old) % M)[:, None]
        s[row, d] = new
    u = U.utility(s[row, spread(it.target)].cpu().numpy(), spread(it.goal).cpu().numpy())
    return u.reshape(draws, n, U.C).mean(0), float(fits.any(-1).all(-1).float().mean())


def spread_codes(net: Net, it: U.Items, draws: int, dev) -> Tensor:
    p = net.codes(torch.as_tensor(it.ex, dtype=torch.long, device=dev).flatten(0, 1)).view(len(it), S, net.n_codes)
    return p[None, :, None].expand(draws, len(it), U.C, S, net.n_codes).reshape(-1, S, net.n_codes)


def percent(score: np.ndarray, eu: np.ndarray, keep: np.ndarray) -> float | None:
    if keep.sum() < 50:
        return None
    return round(100 * float(U.excess_regret(score, eu)[keep].mean() / U.excess_regret(np.zeros_like(eu), eu)[keep].mean()), 1)


@torch.no_grad()
def evaluate(net: Net, seed: int, split: str, n: int, draws: int, lengths=U.LENGTHS, choices: bool = True) -> dict:
    dev, res = net.first.device, {"likelihood": {}, "choices": {}}
    for length in lengths[1:3]:  # 8: trained length, 16: not
        x = trajectories(np.random.default_rng([U.EVAL_SEEDS[split], 5, length]), SCORED, length, np.resize(U.EXAMPLES, SCORED))
        res["likelihood"][length] = {
            "network": round(float(np.mean([likelihood(net, *tensors([v[i:i + 2000] for v in x], dev)).item() for i in range(0, SCORED, 2000)])), 4),
            "best_without_memory": round(exact_likelihood(*x, False), 4), "best_with_memory": round(exact_likelihood(*x, True), 4)}
    print(net.keep, seed, res["likelihood"], flush=True)
    for length in lengths if choices else ():
        for examples in U.EXAMPLES:
            it, eu = U.make_items(U.EVAL_SEEDS[split], n, length, examples)
            rng, parts, size = np.random.default_rng([seed, length, examples]), [], 8
            for _ in range(draws // size):
                parts.append(imagine(net, it, rng, size))
            sampled, single = np.mean([p[0] for p in parts], 0), imagine(net, it, rng, 1, likeliest=True)[0]
            all_, late = np.ones(n, bool), it.delay >= 4
            r = {"digest": it.digest(), "sampled": percent(sampled, eu, all_), "likeliest": percent(single, eu, all_),
                 "sampled_late": percent(sampled, eu, late), "likeliest_late": percent(single, eu, late),
                 "explainable": round(float(np.mean([p[1] for p in parts])), 4)}
            res["choices"][f"{length}-{examples}"] = r
            print(net.keep, seed, length, examples, r, flush=True)
    return res


def references(split: str, n: int, draws: int) -> dict:
    out = {}
    for length in U.LENGTHS:
        for examples in U.EXAMPLES:
            it, eu = U.make_items(U.EVAL_SEEDS[split], n, length, examples)
            all_, late = np.ones(n, bool), it.delay >= 4
            out[f"{length}-{examples}"] = {"digest": it.digest(), "n_late": int(late.sum()), **{
                k: [percent(v, eu, all_), percent(v, eu, late)] for k, v in U.solvers(it, eu, 0, draws).items()}}
    return out


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", choices=(*KEEPS, "references"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--draws", type=int, default=64)
    ap.add_argument("--split", choices=U.EVAL_SEEDS, default="val")
    ap.add_argument("--fix", choices=FIXES, default="plain")
    ap.add_argument("--no-choices", action="store_true", help="score the likelihood only")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.fix != "plain" and a.keep != "commit":
        ap.error("--fix is for commit only")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.keep == "references":
        return write_json(a.out / "references.json", references(a.split, a.n, a.draws))
    out = a.out / f"{a.keep}{'' if a.fix == 'plain' else '-' + a.fix}-s{a.seed}"
    out.mkdir(exist_ok=True)
    if (out / "result.json").exists():
        return
    if (out / "model.pt").exists():  # training finished, evaluation did not
        net, info = Net(a.keep, codes=MORE if a.fix == "more" else CODES), json.loads((out / "train.json").read_text())
        net.load_state_dict(torch.load(out / "model.pt", weights_only=True, map_location="cpu")); net.eval()
    else:
        net, info = train(a.keep, a.seed, a.steps, a.batch, a.lr, a.fix)
        write_json(out / "train.json", info)
        torch.save(net.state_dict(), out / "model.tmp"); os.replace(out / "model.tmp", out / "model.pt")
    cfg = {k: v for k, v in vars(a).items() if k != "out"}
    write_json(out / "result.json", {"config": cfg, **info, **evaluate(net, a.seed, a.split, a.n, a.draws, choices=not a.no_choices)})


if __name__ == "__main__":
    main()
