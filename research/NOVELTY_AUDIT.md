# Novelty audit

**Verdict: the original framing is rejected. A narrower one passes, conditionally.**

## What cannot be claimed

| Claim | Already done by |
|---|---|
| Predicting action consequences before acting | World models generally; ITF, PreVision, SWM, GPC |
| Same-state counterfactual training with a ranking loss (Candidate C) | SURE-Act; also SWM, DWM, CLWM |
| Structured consequences instead of a score | SWM |
| Consequence uncertainty used to buy exact checks (H4) | SWM |
| Prediction accuracy differs from decision quality | ACA, AD-WM, SWM, Low-Error |
| Splitting error into shared and action-specific parts | Low-Error, RAVEL |
| LLMs fail under altered semantics | PLSemanticsBench, PrEx |
| Conditioning a world model on changing dynamics | cRSSM and contextual RL |
| Scoring both sides of an action flip | Certo |

"Rule-conditioned counterfactual consequence prediction under compositional shift" is a union of these. As a headline it would be judged incremental.

## What appears to be open

Every same-state method above branches over **actions** while the rules stay fixed. Every rule-shift study above varies **rules** without comparing executed interventions. We found no work that crosses the two.

> **Contribution statement.** We study whether learned consequence predictors use supplied rules when choosing between interventions. We introduce reversal quads: one state, two interventions and two rule systems that differ in one clause, where the better intervention swaps. Any scorer without a rule–intervention interaction gets no quad fully right, although it can do well on ordinary ranking. We then test, at a fixed budget of executed transitions, whether training data that branches over rules and interventions together improves reversal accuracy on unseen rule combinations.

"We found no work" reflects about a dozen searches on one day. It is not proof of absence. Repeat the search before submission.

## Evidence that the distinction matters

From `research/probes/reversal_probe.py`: 4,000 states per run, seeds 0 and 1, two independent interpreters that agreed on all 384,000 checked executions.

| Program length | Reversals among untied pairs | Rule-blind: ordinary pair accuracy | Rule-blind: quads fully right |
|---|---|---|---|
| 2 | 15% | 73–76% | 0% |
| 4 | 26% | 66% | 0% |
| 8 | 35% | 57–60% | 0% |

The rule-blind scorer averages true utility over 96 sampled rule systems. That approximates the best rule-blind choice for regret, not for pair accuracy. This is a property of our small DSL, not evidence about any trained model.

## Candidate formulations

Scores are judgements from 1 (weak) to 5 (strong).

| | F1: crossed rule × intervention counterfactuals | F2: verification under rule shift | F3: rule-reversal diagnostic for existing LLMs |
|---|---|---|---|
| Question | Does crossed branching teach rule-dependent choice? | Does confidence on *planner-selected* actions stay calibrated when rules shift? | Do current LLMs change their choice when only a rule changes? |
| Novelty | 3 | 2 | 3 |
| Importance | 4 | 3 | 3 |
| Feasibility | 4 | 4 | 5 |
| Reproducibility | 5 | 5 | 4 |
| Benchmark availability | 3 | 3 | 4 |
| Experimental clarity | 5 | 3 | 4 |
| Workshop fit | 4 | 3 | 4 |
| **Total** | **28** | **23** | **27** |

**Primary: F1. Fallback 1: F3**, which reuses the F1 benchmark if the training method fails. **Fallback 2: F2**, which matches Backup C and needs only an uncertainty head.

## What would make this paper rejectable?

1. **"An interpreter solves this."** With complete rules, symbolic execution is exact and cheap. The full-information setting can only be a diagnostic. A practical claim needs incomplete rules or a costly oracle.
2. **"Quads are a contrast set with a new name."** Certo already uses both-correct scoring. The training comparison and the executed consequences must carry the paper.
3. **"Crossed data is just more diverse data."** At equal label counts, branching reduces distinct states. Arms must match labels and report distinct states and rules.
4. **"Predicting consequences is unnecessary."** WRM argues that direct selection is at least as good on the same inputs. A direct scorer with the same data is a mandatory baseline.
5. **"Held-out rules are not new."** Unseen combinations of seen clauses are recombination. Unseen primitives need separate reporting.
6. **"The test set is selected."** Reversal rates differ by clause: 41–47% for write mode against 9–31% for operators. Report by clause and on unselected pairs.
7. **"It is a toy."** Results need at least one pretrained model and one external check, such as PLSemanticsBench programs.
8. **"Someone did the rule-only test first."** Certo's authors have it on their list. This is a live scoop risk.

## Gate decision

Proceed to Stage 2 and the smallest falsifying experiment. Do **not** start pretrained-model training until that experiment passes.
