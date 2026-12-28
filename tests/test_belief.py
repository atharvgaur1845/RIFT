import json
from functools import partial

import numpy as np
import pytest
import torch

from rift import belief as B
from rift import uncertain as U


def data(n=64, length=6, seed=0):
    rng = np.random.default_rng(seed)
    return B.trajectories(rng, n, length, rng.choice(U.EXAMPLES, n))


class Ideal(B.Net):
    """A `commit` network with the true library written in: code z is operator z."""

    def __init__(self):
        super().__init__("commit", d=8, heads=1, layers=1)

    def codes(self, ex):
        ok = torch.as_tensor(U.consistent(ex.numpy()[:, None])[:, 0]).float()
        p = torch.zeros(len(ex), B.CODES)
        p[:, :U.K] = ok / ok.sum(-1, keepdim=True)
        return p.log()

    def table(self):
        t = torch.full((B.CODES, 2, 10, 10, 10, 10), -1e9)
        old = torch.arange(10)
        for z in range(U.K):
            for w in range(2):
                new = (torch.as_tensor(U.TABLE[z]).long()[..., None] + w * old) % 10
                t[z, w].scatter_(-1, new[..., None], 0.0)
        return t


@pytest.mark.parametrize("keep", B.KEEPS)
def test_all_parameters_learn(keep):
    net = B.Net(keep, d=16, heads=2)
    B.likelihood(net, *B.tensors(data(), "cpu")).backward()
    assert not [k for k, p in net.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]


@pytest.mark.parametrize("keep", B.KEEPS)
def test_later_results_do_not_leak_into_earlier_predictions(keep):
    net, x = B.Net(keep, d=16, heads=2).eval(), B.tensors(data(), "cpu")
    first = [v[:, :3] if i < 5 else v for i, v in enumerate(x)]
    changed = [v.clone() for v in x]
    changed[3][:, 3:] = (changed[3][:, 3:] + 1) % 10
    with torch.no_grad():
        full = [B.likelihood(net, *([v[:, :t] if i < 5 else v for i, v in enumerate(c)])) for c in (x, changed) for t in (3,)]
        assert torch.equal(full[0], full[1]) and torch.equal(full[0], B.likelihood(net, *first))


def test_only_memory_and_commit_react_to_what_was_seen_before():
    """Same last step, different earlier results of the same symbol."""
    a, b, old, new, sym, write, ex = B.tensors(data(length=2), "cpu")
    sym[:] = 1
    other = new.clone()
    other[:, 0] = (other[:, 0] + 3) % 10
    for keep in B.KEEPS:
        torch.manual_seed(0)
        net = B.Net(keep, d=16, heads=2).eval()
        def last(n):
            one = [v[:, :1] if i < 5 else v for i, v in enumerate((a, b, old, n, sym, write, ex))]
            return 2 * B.likelihood(net, a, b, old, n, sym, write, ex) - B.likelihood(net, *one)
        with torch.no_grad():
            assert bool((last(new) - last(other)).abs() < 1e-6) == (keep == "none")


def test_ideal_network_reaches_the_exact_likelihood_with_memory():
    x = data(400)
    got = B.likelihood(Ideal(), *B.tensors(x, "cpu")).item()
    assert np.isclose(got, B.exact_likelihood(*x, True), atol=1e-4)
    assert B.exact_likelihood(*x, False) > got + 0.05


def test_ideal_network_imagines_like_the_exact_reference():
    it, eu = U.make_items(5, 200, 8, 1)
    u, explainable = B.imagine(Ideal(), it, np.random.default_rng(0), 100)
    assert explainable == 1.0
    assert np.abs(u - eu).mean() < 0.03
    assert B.percent(u, eu, np.ones(200, bool)) < 3


def test_untrained_network_is_near_random_and_unexplainable():
    it, eu = U.make_items(5, 200, 8, 1)
    u, explainable = B.imagine(B.Net("none", d=16, heads=2).eval(), it, np.random.default_rng(0), 4)
    assert explainable < 0.1 and B.percent(u, eu, np.ones(200, bool)) > 70


def test_training_data_is_seeded_shared_and_true():
    x, y, z = B.batch(0, 3, 32), B.batch(0, 3, 32), B.batch(1, 3, 32)
    assert all((p == q).all() for p, q in zip(x, y)) and not all(p.shape == q.shape and (p == q).all() for p, q in zip(x, z))
    assert np.isfinite(B.exact_likelihood(*x, True))
    assert set(np.unique((x[-1][..., 0] >= 0).sum(-1))) <= set(U.EXAMPLES)


@pytest.mark.parametrize("keep", B.KEEPS)
def test_short_run_saves_and_resumes(keep, tmp_path, monkeypatch):
    monkeypatch.setattr(B, "Net", partial(B.Net, d=16, heads=2, layers=1))  # the full size needs too much memory for a laptop
    monkeypatch.setattr("sys.argv", ["x", "--keep", keep, "--steps", "2", "--batch", "16", "--n", "60", "--draws", "8", "--out", str(tmp_path)])
    monkeypatch.setattr(U, "LENGTHS", (4, 8, 16)); monkeypatch.setattr(U, "EXAMPLES", (4,)); monkeypatch.setattr(B, "SCORED", 2000)
    monkeypatch.setattr(B, "evaluate", lambda *a, f=B.evaluate, **k: f(*a, lengths=(4, 8, 16), **k))
    B.main()
    f = tmp_path / f"{keep}-s0" / "result.json"
    want = f.read_text(); f.unlink()
    B.main()
    assert f.read_text() == want


def tensors(n=64, length=6):
    return B.tensors(data(n, length), "cpu")


@torch.no_grad()
def test_likelihood_follows_its_definition():
    """One code per symbol, kept for the whole trajectory and summed out."""
    torch.manual_seed(0)
    net, (a, b, old, new, sym, write, ex) = B.Net("commit", d=16, heads=2, layers=1, codes=20), tensors()
    logp, prior, total = net.table(), net.codes(ex.flatten(0, 1)).view(len(a), U.S, 20), 0.0
    for i in range(len(a)):
        for s in range(U.S):
            t = (sym[i] == s).nonzero().flatten()
            total -= (prior[i, s] + logp[:, write[i], a[i, t], b[i, t], old[i, t], new[i, t]].sum(-1)).logsumexp(-1)
    assert torch.isclose(B.likelihood(net, a, b, old, new, sym, write, ex), total / a.numel(), atol=1e-4)


def collapsed():
    torch.manual_seed(0)
    net, x = B.Net("commit", d=16, heads=2, layers=1), tensors()
    with torch.no_grad():
        net.enc_head.weight.zero_(); net.enc_head.bias.fill_(-20.0); net.enc_head.bias[3] = 0.0
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    B.likelihood(net, *x).backward()
    return net, opt, x


def test_split_without_noise_changes_nothing_and_with_noise_uses_the_spare_codes():
    net, opt, x = collapsed()
    before = B.likelihood(net, *x).item()
    assert B.split(net, opt, x[-1], noise=0.0) > 0
    assert abs(B.likelihood(net, *x).item() - before) < 1e-4
    share = net.codes(x[-1].flatten(0, 1)).exp().mean(0)
    assert share.max() <= 2 / B.CODES + 1e-4
    net, opt, x = collapsed()
    old = net.code.weight.detach().clone()
    moved = B.split(net, opt, x[-1])
    assert (net.code.weight != old).any(1).sum() == moved and torch.equal(net.code.weight[3], old[3])


def test_split_leaves_evenly_used_codes_alone():
    net, opt, x = collapsed()
    with torch.no_grad():
        net.enc_head.bias.zero_()
    assert B.split(net, opt, x[-1]) == 0


@pytest.mark.parametrize("fix", B.FIXES)
def test_repair_runs_score_the_likelihood_only(fix, tmp_path, monkeypatch):
    monkeypatch.setattr(B, "Net", partial(B.Net, d=16, heads=2, layers=1))  # the full size needs too much memory for a laptop
    monkeypatch.setattr("sys.argv", ["x", "--keep", "commit", "--fix", fix, "--no-choices", "--steps", "2", "--batch", "16", "--out", str(tmp_path)])
    monkeypatch.setattr(B, "SCORED", 500)
    B.main()
    name = "commit" if fix == "plain" else f"commit-{fix}"
    r = json.loads((tmp_path / f"{name}-s0" / "result.json").read_text())
    assert r["choices"] == {} and r["likelihood"].keys() == {"8", "16"}
