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


def decide(result: Result) -> Verdict:
    # TODO(human): return GO, KILL or INCONCLUSIVE using thresholds chosen before seeing data.
    raise NotImplementedError("Set the thresholds before training.")
