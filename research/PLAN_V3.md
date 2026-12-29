# Plan V3: does the model know when to check? (2026-12-29)

> **Parked on 2026-12-29.** See `DOSSIERS.md` for the current direction.

A plan. Nothing here has been measured. It follows a literature search of one day (dozens of searches; notes in `notes_2026-12-29/`), which is not a systematic review. Most papers were read in part. The gates below are fixed before any measurement.

## The question

An agent does not fully know the rules. It imagines what each action would do. **Can it tell when testing a rule first is worth the cost?**

This is the original question of the project (is the model aware of consequences?) in a form with an exact answer.

## The idea

Take two equally likely rules. Action A pays 1 under the first and 0 under the second.

| World | Action B pays | Value of checking the rule first |
|---|---|---|
| Same | in the same cases as A | 0: the choice never changes |
| Opposite | exactly when A does not | 0.5: checking always finds the winner |

Each action on its own looks identical in both worlds: a 50% chance of 1. A model that predicts each action perfectly, but separately, must give both worlds the same answer (0.25 if it treats the actions as independent).

**Small result to prove properly.** Take two such twin tasks, with checking worth 0 in one and *v* in the other, and a checking cost *c* below *v*. Any agent that looks only at separate forecasts checks with the same probability *p* in both. Its total loss is *pc + (1−p)(v−c)*, so at least min(*c*, *v−c*). Better separate forecasts cannot remove it. This follows from known work on joint prediction (2107.09224), which must be credited.

**Method.** Guess the hidden rule once, imagine *all* actions under that same guess, repeat for many guesses. The table of guesses by actions gives both the best action and the value of checking.

- **JEPA part:** learns the guess when the rules are not on a known list (gate 2).
- **RL part:** learns the order of several checks under a budget (gate 3).

Each part must beat a simpler version or it is removed.

## What is already published

| Paper | What it takes from us |
|---|---|
| WhatIf, 2611.33745 (Nov 2026) | Imagining all actions under one shared hidden situation |
| Counterfactual World Models, 2611.24778 (Nov 2026) | A JEPA for "what if" under the same disturbance; proof that separate outcomes do not fix how actions are linked |
| Counterfactual Quotient Models, 2608.22092 | Paired imagined futures, regret bounds |
| CoLaP, 2611.38195 (Nov 2026) | Looking before an irreversible action, linked to the value of information |
| RLVB, 2611.32884 (Nov 2026) | RL that teaches when to gather evidence; needs the exact belief during training |
| SURE-Act, 2610.24194; Ask2Decide, 2611.13015 | Act, check or ask decisions for LLM agents |
| UWM-JEPA, 2605.25313; Ni et al., 2401.08898 | JEPA that predicts future belief |
| 2408.03307; 2606.17832 | Training penalty for beliefs that stay consistent |
| VTA, 1910.00775; ShiftWM-Bench, 2612.01237 | Keeping a guess until it changes; rules that change midway |

**What we may claim if it works:** separate forecasts can be perfect while checking decisions are wrong; twin tasks that isolate this; a measurement of it in trained models against exact answers. **Not** a new way to imagine actions together, and not "JEPA plus RL" as such. We found no paper with this combination, which is weak evidence.

**Why the link between actions can be learned here.** 2611.24778 shows it cannot be learned from single outcomes in general. In our tasks the same hidden rule is used many times in one item, so the repeated use reveals it. This must be stated as an assumption.

## Gate 0: does it matter in our tasks? (no training)

Items: uncertain-rules tasks, 16 and 32 statements, one example per symbol, 2,000 new validation items. Two kinds of check: reveal one symbol's operator, or dry-run one action and see its result. Costs 0.01, 0.02, 0.05 and 0.10.

Solvers: `exact`; `separate` (exact forecast per action, link removed); `never check`; `always check`; a trigger based on total uncertainty.

Measure: utility lost against the exact check-then-act policy, as a percentage of what the better of `never` and `always` loses.

- **Continue** if `separate` loses at least 25% at 16 statements for dry-runs at two or more costs, and the uncertainty trigger also loses at least 25%.
- **Otherwise** build twin tasks on purpose and measure once more. If those need unnatural programs, stop.

## Gate 1: do the networks we have get it wrong? (no training)

`memory` and `commit` + `split`, seeds 0–2, same items:

| Variant | How actions are imagined |
|---|---|
| `memory`, separate | each action on its own |
| `memory`, same random numbers | cheap attempt to link them |
| `memory`, in turn | what it assumed while imagining A is kept in memory for B; the variables are reset |
| `memory`, imagined check | imagine the check's answer, update the memory, choose again |
| `commit`, shared | one guess for all actions |
| `commit`, separate | control: the same network with the link removed |

- **If a `memory` variant is within 5 points of `commit` shared in every seed:** no new network is needed. The paper is the finding, the twin tasks and the free fix.
- **If every `memory` variant is at least 10 points worse in every seed:** go to gate 2.
- **Otherwise:** unresolved; five seeds, once.

My expectation: "in turn" helps but does not close the gap, because small errors add up. It could well be wrong.

Also measured for free: does `memory` become more certain from its own imagined evidence, and does that go with worse choices? If not, the consistency penalty is dropped for good.

## Gate 2: rules not on a list (JEPA has to earn its place)

`commit` has one code per operator, so a short list suits it. New tasks: each symbol is a composition of two operators, with some compositions never seen in training. The exact answer can still be computed.

- **Teacher:** summarises a symbol from many examples.
- **Student:** sees 1–4 examples and predicts a *distribution* over that summary. One draw is kept for all actions and all steps.
- **Needed controls:** the same network trained on likelihood only (as in neural processes and variBAD); `commit` with more codes; `memory`; a JEPA with a single average prediction.

JEPA stays only if it beats the likelihood version by at least 5 points in every seed on unseen compositions. **I expect this to be hard:** JEPA helps when inputs hold much irrelevant detail, and ours hold none. A single average prediction should fail, because the average of two rules is not a rule.

## Gate 3: several checks (RL has to earn its place)

With one check, "check if it is worth more than it costs" is already optimal, so RL has nothing to add. With several checks that rule can fail: two checks may each be worthless alone and decisive together.

- Up to three checks from a budget. Small items, so the best policy can be computed exactly.
- Reward: final utility minus checking costs. The exact belief is never shown in training.
- Compare: RL policy; one-step rule; two-step lookahead; RL without the shared-guess table; RL with shuffled rewards.

RL stays only if it beats the one-step rule by at least 10 points in every seed **and** matches or beats two-step lookahead at lower cost.

## Gate 4: a real language model

Twin database tasks for Qwen3-8B: the same risk per action, but in one twin a dry-run can change the decision and in the other it cannot. Does it dry-run more in the first? The twins differ in one line, so wording is controlled. Then give it the table of imagined outcomes and measure again.

This is the part a reader will care about most. It needs only gate 0 to pass, so it can run beside gate 1.

## What each outcome gives

| Outcome | Paper |
|---|---|
| Gate 0 fails | None from this line; use the backup |
| Gates 0 and 4 show the failure, gate 1 has a free fix | Diagnosis, twin tasks and fix (most likely) |
| Gate 2 or 3 also passes | The same, plus a method |

**Backup question:** an imagined action *changes* an uncertain rule. Does the model confuse "I learned about the rule" with "I changed the rule"? The mechanism is known (VTA); the exact test was not found.

## Main risks

1. `commit` with the textbook formula may be optimal everywhere. Then the network is not the contribution.
2. A reviewer may call the central point obvious. The answer has to be the size of the loss in trained models.
3. The area moves fast: six of the papers above are from November or December 2026.
4. Three seeds are few. Any claim in a paper needs at least five and the unopened test split.

## Read in full before gate 1

2611.33745, 2611.38195, 2611.24778, 2608.22092, 2611.32884, 2107.09224, 2610.24194, 2611.13015. Also search neural processes, variBAD, PEARL and teacher distillation for overlap with gate 2.
