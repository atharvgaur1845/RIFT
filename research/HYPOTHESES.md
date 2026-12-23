# Hypotheses and smallest falsifying experiment

Status: written before any model was trained. Numeric thresholds are fixed in `research/falsification.py`.

**Outcome (added 2026-12-23): KILL.** See `RESULTS_FALSIFICATION.md`. The text below is unchanged.

## Hypotheses

| ID | Statement | Falsified if |
|---|---|---|
| **P (primary)** | With equal executed transitions, crossed rule × intervention data with an interaction objective raises both-correct accuracy on unseen rule combinations, compared with the best non-crossed arm | The 95% interval rules out a gain of 5 points or more (`KILL`) |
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
- **Split:** by family, where a family is a set of three operator meanings under every symbol assignment, write mode and order (56 families). About 20% test, 10% validation, 70% training.
- **Input:** the predictor sees the program after the edit, not the original program plus an edit description.
- **Scoring:** predicted utility is the expected utility under the predicted final-state distribution. Predicted ties count as wrong.
- **Training pairs are not selected for reversals**, so crossed arms get no extra label information.
- **Budget:** one E1 pilot sets the number of executed transitions so that validation IID accuracy lands between 80% and 95%. Only IID accuracy is used for this choice.
- **Tuning:** three loss weights each for E2 and E4 on validation quads; the learning rate is set once, by E1.
- **Primary metric:** both-correct on composition-split reversals, balanced by clause type.
- **Primary contrast:** E4 minus the better of E1 and E2, chosen on validation.
- **Statistics:** 5 seeds; paired bootstrap over seeds and held-out rule systems. The primary contrast is the only confirmatory test.
- **Validity check:** if no arm learns the IID task, the result is inconclusive, not negative.
- **Compute:** local RTX 4060. Run time will be measured in a pilot, not guessed.

## Prior expectation

E1 may win. It sees four times as many distinct states and up to four times as many rule systems for the same number of labels, and diversity often beats pairing. If it does, crossed branching is not a method contribution and the project moves to F3.
