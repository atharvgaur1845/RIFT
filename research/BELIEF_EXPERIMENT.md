# Do networks learn to keep their assumptions? (plan written 2026-12-27, before any training)

Follows `UNCERTAIN_RULES.md`. There, a rollout that forgets what it assumed about the rules loses 28% of the avoidable regret at 16 statements and 58% at 32, while one that keeps its assumptions loses about 1%.

**Question.** Trained only on observed results, does a network learn to stay consistent, and what must it be given to do so?

## Networks

All predict the value written by the current statement, from its operands, the write mode and the examples of its symbol. They differ in what lasts from step to step.

| Name | What lasts | Lowest regret it could reach (16 statements, one example) |
|---|---|---|
| `none` | The state only | About that of `forgets_rules`, 28% |
| `memory` | A learned vector per symbol, updated after each result | 0 |
| `commit` | One of 16 codes per symbol, drawn once from the examples and kept | 0 |

- **Same objective:** the likelihood of the true next result, going on from true states. For `commit` the codes are summed out exactly. No network is told the operators.
- **Same data:** the same fresh batches in the same order; 2–8 statements; 1, 2 or 4 examples; 20,000 steps of 1,024 programs.
- **Not equal:** `commit` is given the idea that a symbol has one fixed meaning; `memory` is given one memory slot per symbol. Parameter counts and compute differ and are reported.
- At test time each network draws its next value from its own forecast and goes on from it (64 rollouts per candidate). Feeding back the likeliest value is reported as well.

In theory `memory` needs nothing more: the best next-result forecast *given everything seen so far* already produces consistent rollouts. If it succeeds, ordinary training is enough and no new method is needed.

## Measures

1. **Learning check:** held-out likelihood per result against the lowest possible, with and without memory, computed exactly.
2. **Primary:** excess regret as a percentage of random, 16 and 32 statements, one example, 1,000 validation items. Items with a delay of 4 or more steps are reported separately.
3. **Explainable rollouts:** the share of imagined futures that at least one rule set could have produced, given the examples.

## Expected

- `none`: likelihood close to its limit, regret near 28% and 58%, many unexplainable rollouts.
- `memory`: good at 8 statements; open at 16 and 32, because it must hold its belief four times longer than in training.
- `commit`: below 10% at both lengths, unless the codes settle in a poor solution.

## Decision, three seeds each

A network counts as **trained** if its likelihood at 8 statements is within 0.03 nats of its own limit. An untrained network supports no conclusion.

| Result at 16 and 32 statements | Meaning and next step |
|---|---|
| `memory` at most half of `none` in every seed, and within 10 points of `commit` | Ordinary training is enough. No new method. Move to a harder question |
| `commit` at least 10 points better than `memory` in every seed | Memory drifts; keeping one drawn assumption helps. Repeat with five seeds, then compare with known methods |
| Neither beats `none` in every seed | Consistency is not learned here. Look at training before architecture |
| Anything else | Unresolved |

## Limits

- Pilot on validation items. The test split stays closed.
- Operands are fetched for the network, so this isolates the uncertainty and says nothing about reading programs.
- `commit` is not a new idea. PETS (Chua et al. 2018, 1805.12114, sections 5 and 7.2 read) compares keeping one ensemble member for a whole rollout (TS-infinity) with drawing one at every step (TS1), and reports only minor differences between propagation methods on its control tasks. There the uncertainty comes from limited training data; here it comes from examples shown in the input. A systematic search for work on that setting is still to be done.

# Results (job 519784, 2026-12-28, three seeds, validation)

All nine runs finished. Files: `experiments/results/belief`. Test split unopened.

**Verdict by the table above: unresolved.** `memory` passes its half of the first row. The other half compares it with `commit`, which did not train, so that comparison supports no conclusion.

## Learning check (nats above the network's own limit at 8 statements; at most 0.03 counts as trained)

| Network | Seed 0 | Seed 1 | Seed 2 | Trained |
|---|---|---|---|---|
| `none` | 0.012 | 0.012 | 0.012 | yes |
| `memory` | 0.010 | 0.023 | 0.016 | yes |
| `commit` | 0.419 | 0.419 | 0.147 | **no** |

## Primary (excess regret, % of random, one example, results sampled)

| | 8 | 16 | 32 |
|---|---|---|---|
| `none`, seeds 0/1/2 | 13.4 / 14.4 / 14.3 | 28.7 / 28.7 / 28.9 | 64.5 / 61.3 / 62.8 |
| `memory`, seeds 0/1/2 | 3.6 / 5.7 / 4.4 | 7.3 / 10.4 / 10.3 | 11.9 / 22.1 / 21.3 |
| `commit`, seeds 0/1/2 (untrained) | 30.6 / 30.0 / 16.2 | 48.5 / 47.4 / 24.4 | 68.7 / 61.5 / 50.1 |
| Exact, forgets its assumptions | 13.6 | 31.6 | 62.4 |
| Exact, keeps them (64 rollouts) | 1.1 | 2.9 | 4.6 |

Delay of 4 or more, one example: `memory` 8.2 / 13.1 / 12.4 at 16 and 13.1 / 23.9 / 25.0 at 32; `none` 35.1 / 41.2 / 39.2 and 65.2 / 66.2 / 67.1.

Explainable rollouts, one example: `memory` 87 / 68 / 77% at 16 and 80 / 56 / 65% at 32; `none` 8% and 2%.

## What this supports

1. **Ordinary training teaches most of the consistency.** In every seed `memory` has well under half the regret of `none`, at two and four times the longest training length. `none` lands about where exact reasoning without memory lands, so its loss comes from forgetting, not from poor learning.
2. **`memory` is not fully consistent.** At 32 it stays 7, 18 and 17 points above exact reasoning. A `commit` that reached the exact score would beat it by more than 10 points in two seeds of three, so the missing comparison could change the verdict.
3. **Feeding back the likeliest value removes much of the gain:** `memory` then scores 42-45% at 16 and 62-65% at 32.

## What it does not support

- Nothing about keeping one drawn assumption. `commit` failed as a trained network, not as an idea.
- No cause for the remaining gap of `memory`. The seed closest to its likelihood limit is also the best at 32, which fits small learning errors adding up, but three seeds cannot separate that from memory drifting beyond the training length.

## Against the predictions

`none` was as expected. `memory` was good at 8, as expected. `commit` was expected below 10% "unless the codes settle in a poor solution". Its loss went flat early (seeds 0 and 1 near 0.57 from about step 5,000; seed 2 fell once more and stopped near 0.31), and its regret rises with more examples at most lengths. Both fit several operators sharing one code. The inspection below confirms it.

## Why `commit` did not train (job 520642, `scripts/inspect_codes.py`)

Several operators share one code, while other codes are never picked.

| Seed | Operators sharing a code | Codes in use (of 16) |
|---|---|---|
| 0 | `add`, `sub`, `rsub`, `absdiff`, `mul_a`, `add_sq` | 8 |
| 1 | the same six | 9 |
| 2 | `add`, `add_sq`; and `sub`, `rsub`, `absdiff` | 10 |

"In use" means picked at least 5% of the time for some operator, given four examples. A shared code gives the right result only 36-73% of the time. Every operator with a code of its own is predicted almost perfectly (1.00), and the examples select its code reliably.

So the design can represent the rules and has room for all of them; the optimisation stopped in a poor solution. This is the familiar problem of unused codes in discrete latent models. Any fix must be fixed in writing before the rerun, and the same learning check and decision table apply.

# Repairing `commit` (plan written 2026-12-28, before any run)

**Aim.** Find a training fix that gives `commit` a fair trial. The likelihood objective, the training distribution and the evaluation are unchanged.

| Run | Change |
|---|---|
| `plain` | None: 16 codes (control) |
| `more` | 64 codes, so operators are less likely to start on the same one |
| `split` | 16 codes. Every 500 steps from step 1,000 to halfway, each unused code (picked less than a tenth of an even share) becomes a slightly perturbed copy of the most used code, if that one has more than twice an even share |

Neither fix is new: spare codes and restarting unused ones are common practice for discrete latent models. Neither is told the operators or how many there are.

**Short comparison.** 6,000 steps with the learning rate schedule shortened to match; seeds 10, 11, 12, which the final runs do not use. Only the likelihood is computed. Regret is not, so the choice cannot follow the final score.

**Choice, fixed now.** Measure: nats above the limit with memory at 8 statements, worst of three seeds.

1. A fix qualifies at 0.05 or less. (The final check stays at 0.03; these runs are shorter.)
2. If both qualify, the lower worst seed wins; within 0.005 of each other, `split` wins, being cheaper.
3. If neither qualifies, there is no full rerun, and the codes are inspected again.
4. If `plain` also qualifies, the failure depends on the seed or the schedule, and that is reported before going on.

**Then** the winner runs for 20,000 steps with seeds 0, 1, 2, and the original decision table applies unchanged. `memory` and `none` are not rerun. `commit` will then have had one round of tuning that `memory` did not have; this must be stated with the result.

## Choice: `split` (job 520659, recorded 2026-12-28 before the full rerun)

Nats above the limit with memory at 8 statements, after 6,000 steps:

| | Seed 10 | Seed 11 | Seed 12 | Qualifies (0.05) |
|---|---|---|---|---|
| `plain` | 0.086 | 0.086 | 0.209 | no |
| `split` | 0.0003 | 0.0008 | 0.0006 | yes |

The three `more` runs were still training. They cannot change the choice: `split` is within 0.001 of the limit, so `more` cannot be better by more than 0.005, and rule 2 gives near-ties to `split`. No regret was computed in these runs.

The full rerun (`scripts/slurm/commit_split_cpu.sbatch`) uses 20,000 steps and seeds 0, 1, 2, with restarts allowed up to step 10,000. The original decision table applies unchanged.

# Full rerun of `commit` with `split` (job 520920, 2026-12-29, seeds 0, 1, 2, validation)

All three seeds finished. Files: `experiments/results/belief/commit-split-s*`; comparison of repairs: `experiments/results/belief-fix`. Test split unopened.

**Verdict by the original table: still unresolved, now with all three networks trained.** At 16 statements `memory` meets the first row. At 32 it is within 10 points of `commit` in one seed and more than 10 points worse in two, so neither the first nor the second row holds.

| One example | Seed 0 | Seed 1 | Seed 2 | Exact, 64 rollouts |
|---|---|---|---|---|
| Likelihood gap at 8: `memory` | 0.010 | 0.023 | 0.016 | |
| Likelihood gap at 8: `commit` | 0.0000 | 0.0001 | 0.0001 | |
| Regret at 16: `memory` | 7.3 | 10.4 | 10.3 | 2.9 |
| Regret at 16: `commit` | 3.0 | 3.0 | 2.5 | 2.9 |
| Regret at 32: `memory` | 11.9 | 22.1 | 21.3 | 4.6 |
| Regret at 32: `commit` | 5.1 | 4.5 | 5.2 | 4.6 |
| Difference at 32 | 6.8 | 17.6 | 16.1 | |

Explainable rollouts at 32: `commit` 99.9% in every seed; `memory` 80 / 56 / 65%.

## What this supports

1. **A repaired `commit` matches exact reasoning** up to sampling noise, at two and four times the longest training length. Every operator has a code of its own in all three seeds.
2. **`commit` has lower regret than `memory` in every seed at 16 and 32 statements.** The size of the advantage varies between seeds, and three seeds are few.
3. **Drawing matters for `commit` too.** Taking the likeliest code and value gives 44-48% at 16 and 59-64% at 32.

## Limits of the comparison

- `commit` had one round of tuning; `memory` had none.
- `commit` is given the true structure of this world: each symbol has one fixed meaning. Its success here says nothing about worlds where that is false.
- `memory` is trained by the criterion but is 0.010-0.023 nats above its limit, against 0.0001 for `commit`. Its worse regret may come from unfinished learning, from drift past the training length, or from both. The seed with the smallest gap also has the smallest regret at 32.
- `split` is a standard kind of repair, not a contribution.

## Comparison of repairs, completed (job 520659)

Gap at 8 statements, seeds 10 / 11 / 12: `plain` 0.086 / 0.086 / 0.209; `more` 0.086 / 0.086 / 0.087; `split` 0.0003 / 0.0008 / 0.0006. Extra codes did not help: with 64 codes, `sub`, `rsub` and `absdiff` still shared one in every seed. The choice of `split` stands.

# Why does `memory` fall short at 32? (plan written 2026-12-29, before any run)

Two readings are open: unfinished learning, or drift past the training length.

## Check 1: error by earlier uses of the symbol (saved `memory` models, no training)

`memory` keeps one vector per symbol, changes it only when that symbol is used, and never sees the step number. So length can only matter through the number of earlier uses. In training there were at most 7; at 32 statements the average symbol is used 8 times.

On 4,000 true trajectories of 32 statements with one example, at every step:

- **error:** KL divergence from the exact forecast, given everything seen so far, to the network's;
- **leak:** probability the network gives to values that no remaining rule allows. One such draw makes a rollout unexplainable.

Main number: mean error at 8-15 earlier uses divided by mean error at 1-3.

| Ratio | Reading |
|---|---|
| 2 or more in every seed | Drift: the belief gets worse beyond the training length |
| 1 or less in every seed | No drift: small errors made at every step add up |
| Anything else | Mixed |

Uses 4-7 are reported separately: they occur in training, but rarely. The repaired `commit` is measured the same way as a control and should be near zero throughout.

## Check 2: three times the training

`memory`, seeds 0, 1, 2, 60,000 steps instead of 20,000, learning rate schedule stretched to match, nothing else changed. Compared with the repaired `commit` (20,000 steps) on the same items, one example.

| Result | Reading and next step |
|---|---|
| At most 10 points behind `commit` in every seed at 16 and 32, and at most half of `none` | Ordinary training is enough. This line ends |
| At least 10 points behind in every seed at 32 | More training does not close the gap. Repeat with five seeds, then compare with known methods |
| Anything else | Unresolved. Reported as it is; training is not extended again |

`memory` then has three times the steps of `commit`. That favours `memory`, which is the right direction for a test of whether ordinary training is enough.

## Result of check 1 (job 521424): no drift

| `memory` | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Mean error, 1-3 earlier uses | 0.015 | 0.062 | 0.038 |
| Mean error, 8-15 earlier uses | 0.009 | 0.029 | 0.021 |
| Ratio | 0.61 | 0.46 | 0.55 |
| Explainable rollouts implied by the leaks, one per step | 81% | 59% | 65% |
| Explainable rollouts measured before | 80% | 56% | 65% |

The ratio is below 1 in every seed, so by the table above there is no drift: small errors at every step add up. The leaks at single steps, 0.5-3.5%, account for almost all of the unexplainable rollouts at 32 statements. `commit` is near zero throughout, as expected of the control.

One caution: later uses are easier, because fewer rules remain possible. A falling error therefore shows that the network does not break down beyond its training length, not that its updates get better. Uses of 16 or more are too few (21 steps) to say anything.
