"""Preregistered decision rule for the smallest falsifying experiment.

Commit this before training. See research/HYPOTHESES.md for the arms.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Verdict(Enum):
    GO = "go"                      # continue to the pretrained-model phase
    KILL = "kill"                  # switch to the F3 diagnostic paper
    INCONCLUSIVE = "inconclusive"  # fix the named cause and rerun once


@dataclass(frozen=True)
class Result:
    """All accuracies are fractions in [0, 1]."""

    gain: float          # E4 minus the better of E1 and E2, both-correct, composition split
    gain_ci_low: float   # 95% paired bootstrap, clustered by rule system
    gain_ci_high: float
    e4_quad_acc: float   # E4 both-correct; rule-blind = 0.00, coin flips = 0.25
    best_iid_acc: float  # best arm's exact final-state accuracy on the IID split


MIN_IID_ACC = 0.80   # below this nothing learned the task, so arms cannot be compared
MIN_GAIN = 0.05      # smallest both-correct gain worth a method paper
MIN_QUAD_ACC = 0.50  # E4 must be right on both sides more often than not (coin flips: 0.25)


def decide(result: Result) -> Verdict:
    """Map the confirmatory result to a verdict.

    KILL needs evidence that any gain is too small to matter (upper bound below
    MIN_GAIN). An interval that merely includes zero is not such evidence.
    """
    if result.best_iid_acc < MIN_IID_ACC:
        return Verdict.INCONCLUSIVE
    if result.gain_ci_high < MIN_GAIN:
        return Verdict.KILL
    if result.gain >= MIN_GAIN and result.gain_ci_low > 0 and result.e4_quad_acc >= MIN_QUAD_ACC:
        return Verdict.GO
    return Verdict.INCONCLUSIVE
