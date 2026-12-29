import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rift import belief as B
from rift import uncertain as U

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import memory_error as E  # noqa: E402

N, L = 200, 12
X = B.trajectories(np.random.default_rng(0), N, L, np.ones(N, int))
P, USES = E.exact_forecasts(*X)
ROW = np.arange(N)[:, None], np.arange(L)[None]


def test_exact_forecasts_match_the_exact_likelihood():
    assert np.allclose(P.sum(-1), 1)
    assert np.isclose(-np.log(P[*ROW, X[3]]).mean(), B.exact_likelihood(*X, True))


def test_uses_count_earlier_steps_with_the_same_symbol():
    sym = X[4]
    want = [[(sym[i, :t] == sym[i, t]).sum() for t in range(L)] for i in range(N)]
    assert np.array_equal(USES, want)


def test_the_exact_forecast_has_no_error_and_a_uniform_one_leaks():
    big = np.where(USES == USES.max(), 8, USES)  # so that no group is empty
    big[0, :2] = 16, 5
    good = E.summary(P, big, np.log(np.maximum(P, 1e-300)))
    assert all(abs(g["error"]) < 1e-9 and g["leak"] < 1e-9 for g in good["groups"].values()) and good["explainable"] > 0.999
    flat = E.summary(P, big, np.full_like(P, np.log(0.1)))
    assert flat["groups"]["1-3"]["leak"] > 0.5 and flat["groups"]["1-3"]["error"] > 1


@pytest.mark.parametrize("keep", B.KEEPS)
def test_forecasts_reproduce_the_training_likelihood(keep):
    torch.manual_seed(0)
    net, x = B.Net(keep, d=16, heads=2, layers=1), B.tensors(X, "cpu")
    logq = E.forecasts(net, *x).numpy()
    assert np.allclose(np.exp(logq).sum(-1), 1, atol=1e-4)
    assert np.isclose(-logq[*ROW, X[3]].mean(), B.likelihood(net, *x).item(), atol=1e-4)
