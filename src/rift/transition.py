"""One instruction at a time: s' = F(s, rule, instruction), rolled out over a program (research/DIAGNOSTIC_EXPERIMENTS.md)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .horizon import EVAL_SEEDS, run
from .model import Block, Predictor
from .semantics import M, N_VARS

CARRIES = ("state", "hidden")


def fetch(rule: Tensor, prog: Tensor) -> Tensor:
    """Instructions in execution order. The program counter is given to the network, not learned."""
    return torch.where(rule[:, 4].view(-1, 1, 1) == 0, prog, prog.flip(1))


class Transition(nn.Module):
    """Two blocks over 4 state tokens, 5 rule tokens and the current instruction. Nothing else of the program is visible.

    carry="state":  the next step gets the decoded state, so a wrong value is fed back as if it were true.
    carry="hidden": the next step gets the hidden state tokens; the decoded state is only read out.
    Both have the same parameters.
    """

    tied = False  # rift.horizon.evaluate: there is no separate number of loops to vary

    def __init__(self, carry: str, d: int = 256, heads: int = 8, layers: int = 2):
        super().__init__()
        if carry not in CARRIES:
            raise ValueError(carry)
        self.carry, self.embed = carry, Predictor(d, 0, heads, 1)
        self.embed.pos = None
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))

    def start(self, state: Tensor) -> Tensor:
        return self.embed.value(state) + self.embed.var.weight

    def rules(self, rule: Tensor) -> Tensor:
        e = self.embed
        return e.slot.weight + torch.cat([e.prim(rule[:, :3]), e.write(rule[:, 3:4]), e.order(rule[:, 4:5])], 1)

    def step(self, h: Tensor, rules: Tensor, ins: Tensor) -> Tensor:
        """State tokens, rule tokens and one instruction (B, 4) to the next state tokens."""
        e, q = self.embed, ins + 1
        x = torch.cat([h, rules, (e.dst(q[:, 0]) + e.src1(q[:, 1]) + e.sym(q[:, 2]) + e.src2(q[:, 3]))[:, None]], 1)
        for b in self.blocks:
            x = b(x)
        return e.norm(x[:, :N_VARS])

    def forward(self, state: Tensor, rule: Tensor, prog: Tensor, loops: int | None = None) -> tuple[Tensor, Tensor]:
        """Free-running rollout. Logits of the last state (B, 4, 10) and of the state after each step (B, L, 4, 10)."""
        h, r, ins, out = self.start(state), self.rules(rule), fetch(rule, prog), []
        for t in range(prog.shape[1]):
            h = self.step(h, r, ins[:, t])
            out.append(self.embed.head(h))
            h = self.start(out[-1].argmax(-1)) if self.carry == "state" else h + self.embed.var.weight
        return out[-1], torch.stack(out, 1)

    def loss(self, state: Tensor, rule: Tensor, prog: Tensor, steps: Tensor) -> Tensor:
        """Every step is supervised. "state" learns single transitions from true states; "hidden" learns through its rollout."""
        if self.carry == "state":
            before, length = torch.cat([state[:, None], steps[:, :-1]], 1), prog.shape[1]
            h = self.step(self.start(before.flatten(0, 1)), self.rules(rule.repeat_interleave(length, 0)), fetch(rule, prog).flatten(0, 1))
            logits = self.embed.head(h)
        else:
            logits = self(state, rule, prog)[1]
        return F.cross_entropy(logits.float().reshape(-1, M), steps.reshape(-1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--carry", choices=CARRIES, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=2**20)
    ap.add_argument("--steps", type=int, default=16_000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--split", choices=EVAL_SEEDS, default="val")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r = run(a.carry, a.seed, a.out, "none", a.n, a.steps, lr=a.lr, split=a.split, net=lambda: Transition(a.carry), loss=Transition.loss)
    print(json.dumps({"config": r["config"], "params": r["params"], "seconds": r["train_seconds"],
                      "by_length": {k: [v["state_acc"], v["quad_both"]] for k, v in r["metrics"].items()}}))


if __name__ == "__main__":
    main()
