import numpy as np
import pytest
import torch

from rift.data import make_groups, rule_splits
from rift.diagnostics import diagnose, load, rollout, segment
from rift.horizon import Net, predict, run
from rift.semantics import execute
from rift.serial import trace
from rift.transition import CARRIES, Transition, fetch


def sample(n=64, length=8):
    g = make_groups([5, length], n, 1, 1, rule_splits()["train"], length)
    return g.state, g.rule[:, 0], g.prog[:, 0]


def tensors(*a):
    return [torch.from_numpy(np.ascontiguousarray(x)).long() for x in a]


class Fake(torch.nn.Module):
    """The exact interpreter. If `slip`, every call misreads variable 0 in a tenth of the states; `limit` breaks longer programs."""

    def __init__(self, slip=False, limit=None):
        super().__init__()
        self.w, self.slip, self.limit = torch.nn.Parameter(torch.zeros(1)), slip, limit

    def forward(self, s, c, p, loops=None):
        s = s.clone()
        if self.slip:
            s[:, 0] = torch.where(s.sum(1) % 10 == 0, (s[:, 0] + 1) % 10, s[:, 0])
        y = torch.from_numpy(trace(c.numpy(), p.numpy(), s.numpy())[0]).long()
        if self.limit and p.shape[1] > self.limit:
            y = (y + 1) % 10
        z = torch.nn.functional.one_hot(y, 10).float()
        return z[:, -1], z


def test_segments_run_in_execution_order():
    s, c, p = sample(300, 12)
    steps, x = trace(c, p, s)[0], s
    for a in range(0, 12, 5):
        b = min(a + 5, 12)
        x = execute(c, segment(c, p, a, b), x)
        assert (x == steps[:, b - 1]).all()


def test_fetch_gives_the_executed_instruction():
    s, c, p = sample(200, 6)
    q = fetch(*tensors(c, p)).numpy()
    for t in range(6):
        assert (q[:, t] == segment(c, p, t, t + 1)[:, 0]).all()


def test_perfect_model_is_right_in_every_condition():
    for r in diagnose(Fake(), n=200, lengths=(4, 12)).values():
        assert set(r["true_refresh"].values()) == set(r["own_restart"].values()) == {1.0} and r["compounding"] == 0


def test_length_limit_and_state_errors_look_different():
    """A model that only fails on long inputs is repaired by restarting from its own state; one with state errors is not."""
    limit = diagnose(Fake(limit=8), n=300, lengths=(16,))[16]
    assert limit["own_restart"]["none"] == 0 and limit["own_restart"][8] == limit["true_refresh"][8] == 1
    slip = diagnose(Fake(slip=True), n=2000, lengths=(16,))[16]
    assert slip["true_refresh"][1] > 0.75 and slip["true_refresh"][1] > slip["own_restart"][1] + 0.2


def test_refresh_uses_the_true_state_and_restart_uses_the_prediction():
    s, c, p = sample(500, 4)
    steps, seen, net = trace(c, p, s)[0], [], Fake(slip=True)
    net.register_forward_pre_hook(lambda _, a: seen.append(a[0].numpy()))
    rollout(net, s, c, p, 2, steps)
    own = rollout(net, s, c, p, 2)
    assert (seen[1] == steps[:, 1]).all() and (seen[3] == own[:, 1]).all() and (seen[3] != seen[1]).any()


@pytest.mark.parametrize("carry", CARRIES)
def test_transition_rolls_out_step_by_step(carry):
    m, (s, c, p) = Transition(carry).eval(), sample(32, 5)
    with torch.no_grad():
        mid = m(*tensors(s, c, p))[1]
        first = m(*tensors(s, c, segment(c, p, 0, 1)))[0]
    assert torch.allclose(mid[:, 0], first, atol=1e-5)
    # Later instructions must not be visible to earlier steps.
    q = p.copy()
    q[c[:, 4] == 0, 3:] = -1
    q[c[:, 4] == 1, :2] = -1
    with torch.no_grad():
        assert torch.allclose(m(*tensors(s, c, q))[1][:, :3], mid[:, :3], atol=1e-5)
    # Restarting from its own decoded state changes nothing when that is what is carried anyway.
    same = (rollout(m, s, c, p, 1) == rollout(m, s, c, p, 5)).all()
    assert same if carry == "state" else True


def test_both_carries_have_the_same_parameters():
    a, b = (Transition(c) for c in CARRIES)
    assert {k: v.shape for k, v in a.state_dict().items()} == {k: v.shape for k, v in b.state_dict().items()}


@pytest.mark.parametrize("carry", CARRIES)
def test_transition_learns_and_uses_all_weights(carry):
    torch.manual_seed(0)
    s, c, p = sample(64, 6)
    y = torch.from_numpy(trace(c, p, s)[0]).long()
    m, first = Transition(carry), None
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for _ in range(40):
        loss = m.loss(*tensors(s, c, p), y)
        first = first or loss.item()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    assert loss.item() < 0.7 * first
    assert not [k for k, v in m.named_parameters() if v.grad is None]


def test_unshared_network_reports_its_final_state_on_long_programs():
    m, (s, c, p) = Net(False).eval(), sample(16, 12)
    x = rollout(m, s, c, p, 12)
    assert (x[:, 8:11] == -1).all() and (x[:, -1] == predict(m, s, c, p)[0].argmax(-1).numpy()).all()


@pytest.mark.parametrize("positions", ("none", "rand"))
def test_saved_runs_can_be_diagnosed(tmp_path, positions, monkeypatch):
    monkeypatch.setattr("rift.horizon.evaluate", lambda *a: {})  # slow, and tested in test_horizon.py
    kw = dict(n=7 * 128, steps=4, batch=64, compile_=False)
    if positions == "none":
        run("state", 1, tmp_path, "none", net=lambda: Transition("state"), loss=Transition.loss, **kw)
    else:
        run("TS", 1, tmp_path, "rand", **kw)
    net, config, longest = load(tmp_path)
    r = diagnose(net, n=50, lengths=(4, 24), longest=longest)
    assert ("none" in r[24]["own_restart"]) == (positions == "none") and 8 in r[24]["own_restart"]
