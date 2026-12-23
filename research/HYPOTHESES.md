# Hypotheses and smallest falsifying experiment

Status: written before any model was trained. Numeric thresholds are fixed in `research/falsification.py`.

## Hypotheses

| ID | Statement | Falsified if |
|---|---|---|
| **P (primary)** | With equal executed transitions, crossed rule × intervention data with an interaction objective raises both-correct accuracy on unseen rule combinations, compared with the best non-crossed arm | The paired interval includes zero, or the gain is below the preset minimum |
| H1 | Ordinary metrics overstate rule use: models can score well on state and pair accuracy while failing reversals | Reversal accuracy is fully explained by per-query accuracy |
| H2 | Explicit rule input helps on unseen combinations | The rule-masked control matches |
| H3 | Predicting consequences beats direct scoring for selection | The direct scorer matches or wins. WRM predicts this |
| H4 | Confidence stays useful for the action the planner selects | Selected-action risk–coverage is no better than random deferral |
| H5 | Gains survive on unseen combinations | The gain exists only on IID |

## The experiment

A small transformer (2–5M parameters), trained from scratch so that no pretrained prior is involved, on the probe DSL with 4-statement programs. It outputs the final state.

| Arm | Branching per state (actions × rules) | Objective |
|---|---|---|
| E0 | 1 × 1, rules masked | Forward prediction (control) |
| E1 | 1 × 1 | Forward prediction |
| E2 | 4 × 1 | Forward + same-state ranking (SURE-Act style) |
| E3 | 2 × 2 crossed | Forward prediction |
| E4 | 2 × 2 crossed | Forward + interaction loss on D(r_1) − D(r_2) |
| E5 | 2 × 2 crossed | Direct utility scorer, no state prediction |

E3 separates the effect of the data from the effect of the objective.

- **Matched:** executed transitions, updates, architecture, tuning trials. **Reported, not matched:** distinct states and rule systems.
- **Split:** about 20% of the 864 rule systems held out as unseen combinations.
- **Primary metric:** both-correct on composition-split reversals, balanced by clause type.
- **Primary contrast:** E4 minus the better of E1 and E2, chosen on validation.
- **Statistics:** 5 seeds; paired bootstrap clustered by held-out rule system. The primary contrast is the only confirmatory test.
- **Validity check:** if no arm learns the IID task, the result is inconclusive, not negative.
- **Compute:** local RTX 4060. Run time will be measured in a pilot, not guessed.

## Prior expectation

E1 may win. It sees four times as many distinct states and up to four times as many rule systems for the same number of labels, and diversity often beats pairing. If it does, crossed branching is not a method contribution and the project moves to F3.
