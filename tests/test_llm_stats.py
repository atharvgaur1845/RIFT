import numpy as np
import pytest

from rift.llm.analyse import correct_p
from rift.llm.checks import MODELS
from rift.llm.stats import boot, cluster_boot, random_effects, t_crit, t_p

SIZES = np.array([70, 48, 48, 48, 73, 69, 66, 34, 55, 28, 56, 50, 57, 44, 54])  # items per operator change in the benchmark
G = np.repeat(np.arange(15), SIZES)


def test_t_distribution_matches_published_tables():
    for df, crit in {4: 2.776, 14: 2.145, 30: 2.042}.items():
        assert t_crit(df) == pytest.approx(crit, abs=1e-3)
        assert t_p(crit, df) == pytest.approx(0.05, abs=1e-3)


def test_cluster_bootstrap_uses_groups_not_items():
    x = np.repeat([0.0, 1.0] * 5, 100)  # ten groups, no variation inside a group
    g = np.repeat(np.arange(10), 100)
    item, cluster = boot(lambda i: x[i].mean(), len(x), 1000), cluster_boot(x, g)
    assert item["high"] - item["low"] < 0.08 and cluster["high"] - cluster["low"] > 0.5
    single = cluster_boot(x, np.arange(len(x)))  # one item per group is the item bootstrap
    assert single["high"] - single["low"] == pytest.approx(item["high"] - item["low"], abs=0.01)


def test_random_effects_agrees_with_the_one_sample_t_test_for_balanced_groups():
    rng = np.random.default_rng(0)
    m = rng.normal(0.1, 0.5, 8)
    e = rng.normal(0, 0.1, (8, 50))
    x = (m[:, None] + e - e.mean(1, keepdims=True)).ravel()
    r = random_effects(x, np.repeat(np.arange(8), 50))
    half = t_crit(7) * m.std(ddof=1) / 8**0.5
    assert (r["value"], r["low"], r["high"]) == pytest.approx((m.mean(), m.mean() - half, m.mean() + half), abs=1e-9)
    assert r["group_sd"] == pytest.approx(m.std(ddof=1), rel=0.02)


def test_random_effects_without_any_variation():
    assert random_effects(np.ones(6), np.repeat([0, 1], 3))["p"] == 0
    r = random_effects(np.zeros(6), np.repeat([0, 1], 3))
    assert r["p"] == 1 and r["low"] == r["high"] == 0


@pytest.mark.parametrize("sd", [0.0, 0.2])
def test_random_effects_interval_covers_the_true_mean(sd):
    rng = np.random.default_rng(3)
    hits = item_hits = 0
    for _ in range(400):
        x = (0.05 + sd * rng.normal(size=15))[G] + 0.6 * rng.normal(size=len(G))
        r = random_effects(x, G)
        hits += r["low"] <= 0.05 <= r["high"]
        item_hits += abs(x.mean() - 0.05) <= 1.96 * x.std() / len(x) ** 0.5
    assert 0.92 <= hits / 400 <= 0.99
    if sd:  # why the item interval must not be read as covering new operator changes
        assert item_hits / 400 < 0.7


def test_holm_family_is_fixed_before_results_arrive():
    planned = [k for k, m in MODELS.items() if m["role"] == "main"]
    assert planned == ["qwen2.5-3b", "qwen3-8b", "qwen2.5-14b"]
    one = {"qwen3-8b": {"L1_did": {"p": 0.01}, "opaque_labels": {k: {"L1_did": {"p": 0.01}} for k in ("label", "word")}}}
    correct_p(one, planned)
    assert one["qwen3-8b"]["L1_did"]["p_holm"] == pytest.approx(0.03)  # times 3, although only one model has finished
    assert one["qwen3-8b"]["opaque_labels"]["label"]["L1_did"]["p_holm_secondary"] == pytest.approx(0.06)
