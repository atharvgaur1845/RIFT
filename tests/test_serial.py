import numpy as np
import pytest
import torch

from rift.data import make_groups, rule_splits
from rift.model import Predictor
from rift.semantics import execute
from rift.serial import ARMS, Cell, Loop, Plain, evaluate, loss_fn, make, run, trace


def sample(n=600):
    g = make_groups([5, 1], n, 1, 1, rule_splits()["train"])
    return g.state, g.rule[:, 0], g.prog[:, 0]


def test_trace_matches_oracle_after_every_step():
    s, c, p = sample()
    steps, info = trace(c, p, s)
    for t in range(4):  # run only the first t + 1 executed statements
        q = p.copy()
        fwd = c[:, 4] == 0
        q[fwd, t + 1:, 0] = -1
        q[~fwd, : 3 - t, 0] = -1
        assert (execute(c, q, s) == steps[:, t]).all()
    assert info["depth"].max() == 4 and (info["raw"] | info["waw"])[info["depth"].max(1) >= 2].all()


def test_plain_network_is_the_e1_network():
    s, c, p = (torch.from_numpy(x).long() for x in sample(8))
    torch.manual_seed(0); a = Predictor(256, 4)
    torch.manual_seed(0); b = Plain(4, False)
    assert torch.equal(a(s, c, p), b(s, c, p)[0])


def test_trace_readout_follows_execution_order():
    s, c, p = (torch.from_numpy(x).long() for x in sample(8))
    m, seen = Plain(4, True), {}
    m.trace_head.register_forward_hook(lambda _, i, o: seen.update(o=o))
    c[:4, 4], c[4:, 4] = 0, 1
    out = m(s, c, p)[1]
    raw = seen["o"].view(8, 4, 4, 10)
    assert torch.equal(out[:4], raw[:4]) and torch.equal(out[4:], raw[4:].flip(1))


def test_loop_shares_weights_and_cell_ignores_deleted_statements():
    n = lambda m: sum(x.numel() for x in m.parameters())
    assert n(Loop(2, True)) == n(Loop(2, False)) == n(Plain(2, False)) < n(Plain(4, False))
    s, c, p = (torch.from_numpy(x).long() for x in sample(8))
    p[..., 0] = -1
    m = Cell()
    assert torch.equal(m(s, c, p)[0], m.head(m.value(s)))


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_learns(arm):
    torch.manual_seed(0)
    s, c, p = sample(64)
    y = torch.from_numpy(trace(c, p, s)[0]).long()
    s, c, p = (torch.from_numpy(x).long() for x in (s, c, p))
    m = make(arm)
    opt, first = torch.optim.AdamW(m.parameters(), 1e-3), None
    for _ in range(80):
        loss = loss_fn(m, arm, s, c, p, y)
        first = first or loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.7 * first
    used = {k for k, v in m.named_parameters() if v.grad is None}
    assert not used, used


def test_run_is_resumable(tmp_path):
    go = lambda: run("A4", 1, 2048, 2, tmp_path / "x", batch=256, compile_=False)
    a, stamp = go(), (tmp_path / "x/model.pt").stat().st_mtime_ns
    b = go()
    assert b["metrics"]["deep_state_acc"] == a["metrics"]["deep_state_acc"]
    assert (tmp_path / "x/model.pt").stat().st_mtime_ns == stamp  # second call did not train
    assert set(a["metrics"]) >= {"deep_state_acc", "by_depth", "by_dependency", "quad_both_deep"}
