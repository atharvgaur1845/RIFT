# Falsification experiment: results

**Verdict: KILL.** Crossed rule × intervention training did not improve rule-dependent decisions. It was worse than the baseline chosen on validation. F1 is dropped as a method contribution and the project moves to F3.

Thresholds, arms, weights and the primary contrast were fixed before the test split was opened (`research/HYPOTHESES.md`, `research/falsification.py`, `experiments/configs/main.json`). Raw outputs: `experiments/results/main/`.

## Primary contrast

E4 minus E2, both-correct on reversal quads under held-out operator families, 5 seeds.

| | Value |
|---|---|
| Gain | **−2.6 points** (95% interval −4.4 to −0.8) |
| Interval resampling operator families instead of rule systems | −4.4 to −0.9 |
| Per seed | −0.9, −3.6, 0.0, −3.4, −5.1 |
| Needed for GO | +5 points, interval above zero |
| Validity check: best IID accuracy | 84.1% (needs 80%) |

## All arms

Means over 5 seeds. Coin flips give 25% both-correct.

| Arm | State accuracy, IID | State accuracy, held-out rules | Pair accuracy | Both-correct |
|---|---|---|---|---|
| E0 rules masked | 2.9% | 2.9% | 63.0% | 0.0% |
| E1 forward | 84.1% | 84.9% | 95.5% | **87.3%** |
| E2 forward + ranking | 83.4% | 84.5% | 95.3% | 86.7% |
| E3 crossed data | 80.5% | 81.5% | 94.4% | 84.0% |
| E4 crossed + interaction loss | 80.4% | 81.2% | 94.3% | 84.1% |
| E5 crossed, direct scorer | n/a | n/a | 65.1% | 12.9% |

## Exploratory contrasts (not confirmatory, not corrected for multiplicity)

- **The data design accounts for the loss.** E3 − E1 is −3.3 points (−5.0 to −1.6).
- **The interaction loss adds nothing measurable.** E4 − E3 is +0.1 points (−0.9 to +0.9).
- **Ranking adds nothing measurable.** E2 − E1 is −0.6 points (−2.7 to +1.5).

The cause of the E3 deficit is not identified. Fewer distinct states cannot be the whole explanation: E2 has the same 65,536 distinct states as E3 and shows no clear deficit against E1. The arms differ in several ways at once, and separating them would need new runs.

## Hypotheses

| ID | Outcome |
|---|---|
| P | **Rejected** at the preregistered threshold |
| H1 | **Not supported for these models.** Both-correct (87.3% for E1) is about what independent per-query errors predict (86.8%). The same holds for E2–E4. Trained models show no separate reversal failure |
| H2 | Supported: E1 beats the rule-masked control by 87.3 points. The control scores 0% by construction (Proposition 1), so this is a sanity check |
| H3 | Not settled. E5 is far worse, but it was trained on one sampled target and goal per state instead of the full final state, and its loss weight was not tuned |
| H4 | Not measured |
| H5 | No gain to test. Held-out rules were no harder than seen ones, so this split does not stress composition |

## Limits

- One synthetic language, 4-statement programs, one model size, one data budget. All arms fit their training data almost perfectly, so this is a data-limited regime.
- E2 beat E1 on validation with one seed, but not on test. The conclusion is the same against E1 (−3.2 points, −4.8 to −1.5).
- Loss weights (0.03, 0.3, 3, 30) were tuned with one seed; 0.3 was chosen for both E2 and E4.
- GPU training is not bitwise reproducible (about 1 point of IID accuracy).
- It does not show that crossed counterfactuals fail in general, or in pretrained models.

## Consequence

A forward model trained on plain, diverse transitions already handles reversals. The open question is F3: do pretrained LLMs follow a stated rule when it contradicts what a familiar symbol normally means? That study is preregistered on branch `exp/llm-diagnostic`.
