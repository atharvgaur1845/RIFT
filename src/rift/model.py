"""Small transformer over 4 state tokens, 5 rule tokens, L statement tokens and an optional goal token."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .semantics import M, N_SYMS, N_VARS, PRIMS


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.n2(x))


class Predictor(nn.Module):
    def __init__(self, d: int = 256, layers: int = 6, heads: int = 8, max_len: int = 8,
                 mask_rules: bool = False, direct: bool = False):
        super().__init__()
        self.mask_rules, self.direct = mask_rules, direct
        e = lambda n: nn.Embedding(n, d)
        self.value, self.var = e(M), e(N_VARS)
        self.prim, self.slot, self.write, self.order = e(len(PRIMS)), e(5), e(2), e(2)
        self.dst, self.src1, self.sym, self.src2 = e(N_VARS + 1), e(N_VARS + 1), e(N_SYMS + 1), e(N_VARS + 1)
        self.pos = e(max_len)
        if direct:
            self.g_target, self.g_goal = e(N_VARS), e(M)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1 if direct else M)
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02 * 16 / d**0.5)

    def forward(self, state: Tensor, rule: Tensor, prog: Tensor, target: Tensor | None = None,
                goal: Tensor | None = None) -> Tensor:
        """Logits (B, 4, 10) over the final state, or a utility (B,) in direct mode."""
        s = self.value(state) + self.var.weight
        r = self.slot.weight.expand(len(state), -1, -1)
        if not self.mask_rules:
            r = r + torch.cat([self.prim(rule[:, :3]), self.write(rule[:, 3:4]), self.order(rule[:, 4:5])], 1)
        q = prog + 1  # deleted statements (-1) use embedding 0
        p = self.dst(q[..., 0]) + self.src1(q[..., 1]) + self.sym(q[..., 2]) + self.src2(q[..., 3])
        p = p + self.pos.weight[: prog.shape[1]]
        parts = [s, r, p]
        if self.direct:
            parts.append((self.g_target(target) + self.g_goal(goal))[:, None])
        x = torch.cat(parts, 1)
        for b in self.blocks:
            x = b(x)
        x = self.head(self.norm(x[:, -1] if self.direct else x[:, :N_VARS]))
        return x.squeeze(-1) if self.direct else x


def expected_utility(logits: Tensor) -> Tensor:
    """Expected utility for every (target, goal), scaled to [-1, 0]. (..., 4, 10) -> (..., 4, 10)."""
    v = torch.arange(M, device=logits.device, dtype=torch.float32)
    cost = (v[:, None] - v[None]).abs() / (M - 1)
    return -(logits.float().softmax(-1) @ cost)
