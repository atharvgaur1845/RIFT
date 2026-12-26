import numpy as np
import pytest
import torch

from rift.data import make_groups, rule_splits
from rift.horizon import ARMS, CLIP, Net, evaluate, loss_fn, predict, run
from rift.semantics import execute
from rift.serial import trace


def sample(n=64, length=8, split="train"):
    g = make_groups([5, length], n, 1, 1, rule_splits()[split], length)
    return g.state, g.rule[:, 0], g.prog[:, 0]


def tensors(*a):
    return [torch.from_numpy(x).long() for x in a]


@pytest.mark.parametrize("length", (2, 8, 16))
def test_trace_matches_oracle_at_every_length(length):
    s, c, p = sample(400, length)
    steps, _ = trace(c, p, s)
    fwd = c[:, 4] == 0
    for t in range(length):
        q = p.copy()
        q[fwd, t + 1:, 0] = -1
        q[~fwd, : length - 1 - t, 0] = -1
        assert (execute(c, q, s) == steps[:, t]).all()


def test_rule_splits_are_disjoint():
    sp = rule_splits()
    assert not len(np.intersect1d(sp["train"], sp["val"])) and not len(np.intersect1d(sp["train"], sp["test"]))


def test_tied_and_untied_differ_only_in_weight_sharing():
    """An untied network holding copies of the tied blocks gives the same outputs at the longest trained length."""
    tied, untied = Net(True).eval(), Net(False).eval()
    untied.load_state_dict({k: v for k, v in tied.state_dict().items() if not k.startswith("blocks")} |
                           {f"blocks.{2 * i + j}.{k}": v for i in range(8) for j in range(2) for k, v in tied.blocks[j].state_dict().items()})
    a, b = (m(*tensors(*sample())) for m in (tied, untied))
    assert torch.allclose(a[0], b[0], atol=1e-5) and torch.allclose(a[1], b[1], atol=1e-5)


def test_no_untrained_position_is_used_on_long_programs():
    m = Net(True)
    assert set(m.distances(16, "cpu").unique().tolist()) == set(m.distances(8, "cpu").unique().tolist()) == set(range(2 * CLIP + 2))
    assert m.embed.pos is None


def test_random_positions_cover_all_slots_and_keep_order():
    m, seen = Net(True, "rand"), []
    m.embed.pos.register_forward_hook(lambda _, i, o: seen.append(i[0]))
    s, c, p = tensors(*sample(512, 4))
    m.train().tokens(s, c, p)
    m.eval().tokens(s, c, p)
    m.tokens(*tensors(*sample(4, 16)))
    assert (seen[0].diff(dim=1) > 0).all() and seen[0].unique().numel() == 16
    assert seen[1].tolist() == [0, 5, 10, 15] and seen[2].tolist() == list(range(16))


@pytest.mark.parametrize("positions", ("rel", "rand"))
def test_statement_order_is_visible(positions):
    m = Net(True, positions).eval()
    if positions == "rel":
        torch.nn.init.normal_(m.blocks[0].bias), torch.nn.init.normal_(m.blocks[1].bias)
    s, c, p = tensors(*sample(8))
    q = p.clone(); q[:, 2], q[:, 5] = p[:, 5], p[:, 2]
    assert not torch.allclose(m(s, c, p)[0], m(s, c, q)[0], atol=1e-4)


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_learns_and_uses_all_weights(arm):
    torch.manual_seed(0)
    s, c, p = sample(64, 8)
    y = torch.from_numpy(trace(c, p, s)[0]).long()
    m, first = Net(ARMS[arm][0]), None
    opt = torch.optim.AdamW(m.parameters(), 5e-4)
    for _ in range(60):
        loss = loss_fn(m, ARMS[arm][1], *tensors(s, c, p), y)
        first = first or loss.item()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    assert loss.item() < 0.8 * first
    unused = {k for k, v in m.named_parameters() if v.grad is None}
    assert not unused, unused


def test_evaluation_scores_a_perfect_predictor_at_100():
    class Oracle(torch.nn.Module):
        tied = True

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, s, c, p, loops=None):
            y = torch.from_numpy(trace(c.numpy(), p.numpy(), s.numpy())[0]).long()
            z = torch.nn.functional.one_hot(y, 10).float() * 50
            return z[:, (loops or z.shape[1]) - 1], z

    r = evaluate(Oracle(), n=500, per_kind=50)
    assert all(v["state_acc"] == v["quad_both"] == 1 and set(v["after_step"]) == {1.0} for v in r.values())
    assert r[16]["state_acc_8_loops"] < 0.5  # stopping halfway must not look right


def test_arms_see_the_same_programs_and_runs_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("rift.horizon.evaluate", lambda net, split: evaluate(net, split, n=100, per_kind=10))  # the full set takes minutes on a CPU
    kw = dict(n=7 * 256, steps=8, batch=64, compile_=False)
    a, b = run("TS", 1, tmp_path / "a", **kw), run("U", 1, tmp_path / "b", **kw)
    assert a["data_digest"] == b["data_digest"] and [x[1] for x in a["log"]] == [x[1] for x in b["log"]]
    stamp = (tmp_path / "a/model.pt").stat().st_mtime_ns
    assert run("TS", 1, tmp_path / "a", **kw) == a and (tmp_path / "a/model.pt").stat().st_mtime_ns == stamp


def test_decision_rule_finds_a_planted_effect_and_no_other():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("s", Path(__file__).parents[1] / "scripts/summarise_horizon.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    noise = np.random.default_rng(0).normal(0, 0.01, (4, 5))
    r = mod.confirm({"U": 0.3 + noise[0], "US": 0.3 + noise[1], "T": 0.95 + noise[2] / 10, "TS": 0.95 + noise[3] / 10})
    assert r["H1_sharing"]["supported"] and not r["H2_labels"]["supported"] and abs(r["H1_sharing"]["mean"] - 0.65) < 0.02
    assert r["extrapolates"] == {"U": False, "US": False, "T": True, "TS": True}
    z = np.array([-1, -0.5, 0, 0.5, 1])
    edge = mod.effect(z + 2.776445 * z.std(ddof=1) / 5**0.5)
    assert abs(edge["p"] - 0.05) < 1e-5 and abs(edge["ci"][0]) < 1e-9


def test_pilot_rules(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).parents[1] / "scripts/summarise_horizon.py"
    ask = lambda stage: subprocess.run([sys.executable, script, tmp_path, stage], capture_output=True, text=True, check=True).stdout.strip()

    def put(name, a8, a16):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / "result.json").write_text(json.dumps({"metrics": {"8": {"state_acc": a8}, "12": {"state_acc": a16}, "16": {"state_acc": a16}}}))

    for arm, hi in (("TS", 0.99), ("US", 0.02)):
        put(f"pilot-rel-{arm}", 0.95, hi), put(f"pilot-rand-{arm}", 0.95, 0.4)
    assert ask("positions") == "rel"
    put("pilot-rel-T", 0.95, 0.97), put("pilot-rel-U", 0.95, 0.01)
    assert ask("need_lr") == "no"
    ask("settings")
    assert json.loads((tmp_path / "settings.json").read_text())["confirm"]  # large gap although no arm is mid-range
    put("pilot-rel-T", 0.95, 0.02), put("pilot-rel-TS", 0.95, 0.03)
    ask("settings")
    assert not json.loads((tmp_path / "settings.json").read_text())["confirm"]  # everyone fails: nothing to confirm
    put("pilot-rel-U", 0.80, 0.01)
    assert ask("need_lr") == "yes"
    for arm in ("U", "US", "T", "TS"):
        put(f"pilot-rel-{arm}-lr3e-4", 0.97 if arm == "U" else 0.5, 0.01)
    ask("settings")
    assert json.loads((tmp_path / "settings.json").read_text())["lr"] == {"U": "3e-4", "US": "1e-3", "T": "1e-3", "TS": "1e-3"}
