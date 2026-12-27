import itertools

import numpy as np
import pytest

from rift import uncertain as U


@pytest.fixture(scope="module", params=[(4, 1), (16, 1), (16, 2)], ids=str)
def data(request):
    return U.make_items(5, 300, *request.param)


def by_hand(ops, write, prog, state):
    """Second interpreter, written without tables or numpy indexing tricks."""
    f = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "max": max, "min": min,
         "absdiff": lambda a, b: abs(a - b), "rsub": lambda a, b: b - a, "add2b": lambda a, b: a + 2 * b, "2a_add": lambda a, b: 2 * a + b,
         "mul_a": lambda a, b: a * b + a, "add_sq": lambda a, b: a + b * b, "near": lambda a, b: 9 - abs(a - b)}
    names, s = list(U.LIBRARY), [int(x) for x in state]
    for d, y, sym, z in prog.tolist():
        v = f[names[ops[sym]]](s[y], s[z])
        s[d] = (s[d] * int(write) + v) % 10
    return s


def test_operators_are_all_different():
    assert len({t.tobytes() for t in U.TABLE}) == U.K == 12


def test_exact_reference_matches_a_second_interpreter(data):
    it, eu = data
    for i in range(12):
        fits = [[o for o in range(U.K) if all(U.TABLE[o, a, b] == r for a, b, r in it.ex[i, s].tolist() if a >= 0)] for s in range(U.S)]
        for c in range(U.C):
            prog = it.prog[i].copy()
            prog[it.k[i]] = it.cand[i, c]
            u = [-abs(by_hand(o, it.write[i], prog, it.state[i])[it.target[i]] - int(it.goal[i])) / 9 for o in itertools.product(*fits)]
            assert np.isclose(np.mean(u), eu[i, c])


def test_true_rules_agree_with_the_examples(data):
    it, _ = data
    assert np.take_along_axis(U.consistent(it.ex), it.truth[..., None], -1).all()


def test_posterior_is_calibrated_after_selection():
    """The true outcome averages to the exact expectation, overall and for the chosen candidate. A filter on `truth` breaks this."""
    it, eu = U.make_items(6, 4000, 8, 1)
    u = U.average(it, np.arange(len(it)), it.truth)
    best = np.arange(len(it)), eu.argmax(1)
    for d in ((u - eu).mean(1), u[best] - eu[best]):
        assert abs(d.mean()) < 4 * d.std() / len(d) ** 0.5
    leak = np.ptp(u, axis=1) >= 0.5
    d = (np.ptp(u, axis=1) - np.ptp(eu, axis=1))[leak]
    assert d.mean() > 0.1


def test_candidates_differ_and_share_what_they_write(data):
    it, eu = data
    assert (it.cand[:, :, 0] == it.cand[:, :1, 0]).all()
    assert all(len({x.tobytes() for x in c}) == U.C for c in it.cand)
    assert (np.ptp(eu, axis=1) >= U.MIN_GAP).all()


def test_choice_cannot_reach_the_target_before_the_delay(data):
    it, _ = data
    br, row = it.branches(), np.arange(len(it))
    ends = np.stack([U.execute(it.truth, it.write, br[:, c], it.state, it.k + it.delay - 1)[row, it.target] for c in range(U.C)], 1)
    assert (ends == ends[:, :1]).all()
    assert ((it.delay >= 0) & (it.k + it.delay < it.prog.shape[1])).all()


def test_sampling_approaches_the_exact_reference(data):
    it, eu = data
    assert np.abs(U.sampled(it, np.random.default_rng(0), 400) - eu).mean() < 0.02


def test_all_solvers_are_exact_when_rules_are_known(data):
    it, _ = data
    every = np.stack(np.meshgrid(np.arange(10), np.arange(10), indexing="ij"), -1).reshape(-1, 2)
    ex = np.empty((len(it), U.S, 100, 3), np.int8)
    ex[..., :2] = every
    ex[..., 2] = U.TABLE[it.truth[..., None], every[:, 0], every[:, 1]]
    it = U.Items(**{**it.__dict__, "ex": ex})
    want = U.average(it, np.arange(len(it)), it.truth)
    rng = np.random.default_rng(0)
    for got in (U.exact(it), U.likeliest(it), U.marginals(it), U.sampled(it, rng, 2), U.sampled(it, rng, 2, per_step=True)):
        assert np.allclose(got, want)


def test_separate_variables_is_exact_for_one_step():
    """With one statement nothing is lost, in both write modes and when a variable is read twice or also written."""
    rng = np.random.default_rng(3)
    it = U._draw(rng, 3000, 1, 1)
    it = it.take(U.consistent(it.ex).sum(-1).prod(-1) <= 200)
    assert np.allclose(U.marginals(it), U.exact(it))


def test_excess_regret_and_ties():
    eu = np.array([[-0.1, -0.5, -0.3, -0.3]])
    assert np.isclose(U.excess_regret(eu, eu), 0)
    assert np.isclose(U.excess_regret(np.zeros((1, 4)), eu), 0.2)


def test_same_seed_same_items():
    a, b, c = (U.make_items(s, 50, 8, 1)[0].digest() for s in (1, 1, 2))
    assert a == b != c
