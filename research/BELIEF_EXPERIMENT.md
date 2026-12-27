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
