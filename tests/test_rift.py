import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rift.data import make_groups, make_quads, rule_splits
from rift.evaluate import build, evaluate
from rift.model import Predictor, expected_utility
from rift.semantics import CLAUSE_SIZES, N_RULES, PRIMS, clauses, execute, family_ids, rule_ids
from rift.train import interaction_loss, parser, rank_loss, run, true_utility

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT / "research/probes")]
import reversal_probe as ref  # noqa: E402
from falsification import Result, Verdict, decide  # noqa: E402

POOLS = rule_splits()


def test_oracle_matches_both_independent_interpreters():
    g = make_groups(3, 6000, 1, 1, np.arange(N_RULES))
    seen = set()
    for s, p, c, f in zip(g.state, g.prog[:, 0], g.rule[:, 0], g.final[:, 0, 0]):
        rule = (tuple(PRIMS[i] for i in c[:3]), ref.WRITES[c[3]], ref.ORDERS[c[4]])
        prog = tuple(tuple(int(v) for v in x) for x in p if x[0] >= 0)
        st = tuple(int(v) for v in s)
        assert ref.run(rule, prog, st) == ref.run_compiled(rule, prog, st) == tuple(f)
        seen.add(rule)
    assert len(seen) > 0.99 * N_RULES


def test_rule_ids_round_trip_and_families():
    ids = np.arange(N_RULES)
    assert (rule_ids(clauses(ids)) == ids).all()
    assert len(np.unique(family_ids(ids))) == 56


def test_splits_are_disjoint_by_family_and_cover_every_clause_value():
    fams = {k: set(family_ids(v)) for k, v in POOLS.items()}
    assert not (fams["train"] & fams["val"] or fams["train"] & fams["test"] or fams["val"] & fams["test"])
    assert sum(map(len, POOLS.values())) == N_RULES
    c = clauses(POOLS["train"])
    assert all(len(np.unique(c[:, i])) == CLAUSE_SIZES[i] for i in range(5))


@pytest.mark.parametrize("split", ["val", "test"])
def test_quads_are_strict_reversals_on_held_out_rules(split):
    q = make_quads(1, 200, POOLS[split])
    g = q.groups
    assert (q.gap[:, 0] * q.gap[:, 1] < 0).all()
    assert ((g.rule[:, 0] != g.rule[:, 1]).sum(1) == 1).all()
    assert np.isin(rule_ids(g.rule), POOLS[split]).all()
    assert (np.bincount(g.kind) == 200).all()
    changed = (g.rule[:, 0] != g.rule[:, 1]).argmax(1)
    assert (np.maximum(changed - 2, 0) == g.kind).all()
    n = np.arange(len(g))
    for j in range(2):  # recompute the gap from a fresh execution
        u = [-abs(execute(g.rule[:, j], g.prog[:, i], g.state)[n, q.target].astype(int) - q.goal) for i in range(2)]
        assert (u[0] - u[1] == q.gap[:, j]).all()


@pytest.mark.parametrize("a,r", [(1, 1), (4, 1), (2, 2)])
def test_training_groups_are_deterministic_and_do_not_leak(a, r):
    g = make_groups([1000, a, r], 40_000 // (a * r), a, r, POOLS["train"])
    assert g.digest() == make_groups([1000, a, r], 40_000 // (a * r), a, r, POOLS["train"]).digest()
    assert np.isin(rule_ids(g.rule), POOLS["train"]).all()
    assert g.final[..., 0].size == 40_000
    for split in ("val", "test"):
        ev = build(split, 200, 4000)
        assert not g.row_keys() & (ev["iid"].row_keys() | ev["menu"].row_keys() | ev["quads"].groups.row_keys())


def test_rule_masked_model_never_solves_a_quad():
    torch.manual_seed(0)
    m, _ = evaluate(Predictor(32, 1, 4, mask_rules=True), build("val", 100, 400))
    assert m["quad_both"] == 0 and m["quad_side_acc"] <= 0.5


def test_losses_vanish_for_perfect_predictions_and_not_for_additive_ones():
    g = make_groups(5, 500, 2, 2, POOLS["train"])
    final = torch.from_numpy(g.final).long()
    true = true_utility(final)
    perfect = expected_utility(torch.nn.functional.one_hot(final, 10) * 100.0)
    assert torch.allclose(perfect, true, atol=1e-5)
    assert interaction_loss(perfect, true) < 1e-6 and rank_loss(perfect[:, :, 0], true[:, :, 0]) < 1e-5
    additive = true.mean(1, keepdim=True) + true.mean(2, keepdim=True)
    assert interaction_loss(additive, true) > 1e-3


@pytest.mark.parametrize("arm", ["E0", "E1", "E2", "E3", "E4", "E5"])
def test_every_arm_trains_end_to_end(arm, tmp_path):
    args = f"--arm {arm} --n 2048 --steps 12 --batch 256 --d 32 --layers 1 --weight 0.3 --per-kind 20 --n-eval 400"
    cfg = parser().parse_args([*args.split(), "--out", str(tmp_path)])
    res = run(cfg)
    assert res["data"]["executions"] == 2048
    assert 0 <= res["metrics"]["quad_both"] <= 1
    assert run(argparse.Namespace(**vars(cfg))) == res  # finished runs are not repeated


@pytest.mark.parametrize("args,want", [
    ((0.10, 0.06, 0.14, 0.80, 0.70), Verdict.INCONCLUSIVE),  # nothing learned the task
    ((0.10, 0.06, 0.14, 0.80, 0.90), Verdict.GO),
    ((0.10, 0.06, 0.14, 0.40, 0.90), Verdict.INCONCLUSIVE),  # real gain, still poor rule use
    ((0.01, -0.01, 0.03, 0.80, 0.90), Verdict.KILL),         # precise and too small
    ((-0.10, -0.12, -0.08, 0.80, 0.90), Verdict.KILL),
    ((0.04, -0.05, 0.13, 0.80, 0.90), Verdict.INCONCLUSIVE),  # too noisy to say
])
def test_decision_rule(args, want):
    assert decide(Result(*args)) is want


def test_bootstrap_recovers_known_effects():
    from rift.analysis import bootstrap
    rng = np.random.default_rng(0)
    kind, cluster = np.repeat(np.arange(3), 1000), rng.integers(0, 100, 3000)
    base, better = (rng.random((5, 3000)) < p for p in (0.5, 0.6))
    mean, low, high = bootstrap(better.astype(float) - base, kind, cluster, 1000)
    assert low < 0.1 < high and low > 0 and high - low < 0.1
    _, low, high = bootstrap((rng.random((5, 3000)) < 0.5).astype(float) - base, kind, cluster, 1000)
    assert low < 0 < high


def test_audit_executor_matches_oracle_and_tracks_depth():
    from audit_e1 import faults, run_steps

    g = make_groups([77, 0], 3000, 1, 1, rule_splits()["test"])
    rule, prog = g.rule[:, 0], g.prog[:, 0]
    clean, _, _ = run_steps(rule, prog, g.state)
    assert (clean == g.final[:, 0, 0]).all()
    # Every fault changes some outcomes; none changes all of them.
    for name, alt in faults(rule, prog, g.state).items():
        changed = (alt != clean).any(-1).mean()
        assert 0 < changed < 1, name

    # d0 = d1+d2, d3 = d0+d1, d3 = d3+d3: one chain of three; overwrite mode ignores the old destination.
    p = np.array([[[0, 1, 0, 2], [3, 0, 0, 1], [3, 3, 0, 3], [-1, 0, 0, 0]]], np.int8)
    s = np.array([[1, 2, 3, 4]], np.int8)
    fwd = np.array([[0, 0, 0, 0, 0]], np.int8)
    final, _, depth = run_steps(fwd, p, s)
    assert final.tolist() == [[5, 2, 3, 4]] and depth.tolist() == [[1, 0, 0, 3]]
    # Reverse order: d3 = 4+4, then d3 = d0+d1 = 3 overwrites it, so its chain has length one.
    final, _, depth = run_steps(np.array([[0, 0, 0, 0, 1]], np.int8), p, s)
    assert final.tolist() == [[5, 2, 3, 3]] and depth.tolist() == [[1, 0, 0, 1]]
