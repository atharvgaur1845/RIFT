# Choices under partly known rules (plan written 2026-12-27, before any measurement)

First part of RIFT-Bench 2. The diagnosis showed that with fully given rules a one-step network is exact at 32 statements, so there is nothing left to study there. Here the operators are hidden and only partly revealed by examples.

## Item

- Eight variables (0–9), a program of 4, 8, 16 or 32 statements, four operator symbols. The write mode is given. Statements run forward.
- Each symbol means one of 12 operators, equally likely and independent. The item shows 1, 2 or 4 random examples (a, b, result) per symbol.
- At step k there are four candidate statements that write the same variable. Utility is minus the distance between a target variable and a goal value at the end, divided by 9.
- **Exact reference.** The rule sets that agree with the examples can be listed. All are equally likely, so the average over them is the best possible forecast.
- **Items are selected only by what the solver sees:** at most 1,024 consistent rule sets, the target can depend on the choice, and best and worst candidate differ by at least 0.05 in exact expected utility. Selecting on the true rules would make the reference wrong. A test covers this.
- Delay is read from the program text: steps from k until the target can first depend on the choice.

## Measure

**Excess regret:** expected utility lost against the best choice possible with the same evidence. The exact reference scores 0. Reported as a percentage of the excess regret of a random choice. Regret that remains because evidence is missing is reported apart; no solver can remove it.

## Solvers without training

| Solver | What it gives up |
|---|---|
| `exact_sampled` | Nothing but sampling noise (256 rule sets); the control for the sampled solvers |
| `one_guess` | Uncertainty: commits to one consistent rule set |
| `likeliest_state` | Uncertainty about the state: feeds back the most likely next value, as our `state` network does |
| `separate_variables` | Links between variables and between steps; keeps one distribution per variable |
| `forgets_rules` | Consistency over time: draws the operators again at every step |
| `ignores_examples`, `short_sighted`, `random` | Shortcut checks |

## Gate, fixed before measuring

Decided on validation items with **16 statements and one example per symbol**, 2,000 items. The tasks are worth training on only if:

1. a random choice has an excess regret of at least 0.05;
2. `ignores_examples` and `short_sighted` each keep at least 50% of the random regret (no shortcut);
3. `likeliest_state` keeps at least 10% (the network we already have cannot solve it, even if perfect).

What the network has to carry follows from two more numbers, each judged at 10%:

| `separate_variables` | `forgets_rules` | Meaning |
|---|---|---|
| Below 10% | Below 10% | A distribution per variable is enough; no special memory is needed |
| At least 10% | Below 10% | Links between variables must be carried |
| Any | At least 10% | What the rollout assumed about the rules must be carried through time |

If the gate fails, the tasks are changed and measured again on new items, and the failure stays in this file.

## Limits known in advance

- The solver is told the library of operators and that they are equally likely. Operators outside the library are not covered.
- The expected utility of each branch is enough for the best choice here. The joint distribution of two branches is not needed, so this task cannot show that comparing branches has value of its own (the claim behind BPPS). It can show that keeping rule beliefs over time has value.
- Rule families are not held out: that would change the prior and make the reference inexact. Length and delay are the shifts studied first.
- These solvers bound what a kind of memory can achieve. They say nothing about what a trained network will learn.

# Measured (2026-12-27): the gate passes

Validation items, 2,000 per row, nothing trained. Excess regret as a percentage of a random choice; 0 is the best possible with the evidence. Sources: `experiments/results/uncertain/`. Intervals are 95% bootstrap intervals over items.

| Statements | Examples | `likeliest_state` | `one_guess` | `separate_variables` | `forgets_rules` | `exact_sampled` | `ignores_examples` | `short_sighted` |
|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 25.7 | 27.4 | 3.7 | 3.3 | 0.2 | 60.4 | 18.6 |
| 4 | 2 | 9.5 | 8.9 | 0.8 | 0.7 | 0.0 | 68.4 | 20.3 |
| 4 | 4 | 1.2 | 1.1 | 0.1 | 0.1 | 0.0 | 71.5 | 20.8 |
| 8 | 1 | 35.1 | 36.2 | 11.0 | 10.5 | 0.3 | 69.0 | 33.9 |
| 8 | 2 | 14.8 | 13.0 | 3.2 | 2.8 | 0.0 | 81.9 | 40.6 |
| 8 | 4 | 2.4 | 2.1 | 0.4 | 0.2 | 0.0 | 81.5 | 42.4 |
| 16 | 1 | 54.0 | 46.9 | 33.2 | 27.7 | 0.8 | 82.9 | 52.0 |
| 16 | 2 | 23.0 | 17.6 | 14.8 | 11.3 | 0.0 | 86.2 | 58.8 |
| 16 | 4 | 4.3 | 3.1 | 2.9 | 1.6 | 0.0 | 92.4 | 62.3 |
| 32 | 1 | 76.7 | 60.5 | 70.6 | 58.2 | 1.3 | 96.6 | 73.1 |
| 32 | 2 | 37.0 | 23.4 | 39.6 | 26.2 | 0.1 | 97.3 | 79.0 |
| 32 | 4 | 7.3 | 4.2 | 8.0 | 4.1 | 0.0 | 96.2 | 77.9 |

At the gate setting (16 statements, one example):

| Condition | Measured | Passed |
|---|---|---|
| Random excess regret at least 0.05 | 0.110 | Yes |
| `ignores_examples` at least 50% | 82.9% [78.7, 86.7] | Yes |
| `short_sighted` at least 50% | 52.0% [48.8, 55.0] | Yes, narrowly: the interval reaches below 50 |
| `likeliest_state` at least 10% | 54.0% [51.0, 57.0] | Yes |

`forgets_rules` keeps 27.7% [25.4, 30.2] and `separate_variables` 33.2% [30.3, 36.1]. By the table fixed in advance, **what the rollout assumed about the rules must be carried through time.**

- The cost of forgetting grows with length: 3.3, 10.5, 27.7 and 58.2% at 4, 8, 16 and 32 statements with one example.
- It almost disappears when four examples settle the rules (1.6% at 16). The difficulty comes from uncertainty, as intended.
- `short_sighted` passes narrowly because many items let the choice reach the target at once. On items with a delay of at least 4 steps it is no better than random by construction. Those items must always be reported separately.
- `one_guess` and `forgets_rules` err in opposite ways: one is consistent but certain, the other uncertain but inconsistent.

## What this does not show

- It is a property of the tasks, not of any trained network.
- **The remedy is known.** Drawing the rules once per rollout and averaging (`exact_sampled`) is nearly exact. Keeping one sampled model for a whole rollout, against drawing it again at every step, is an established distinction in model-based reinforcement learning (TS-infinity and TS-1 in PETS, Chua et al. 2018; cited from memory, to be read). A network that does this would not be new by itself. The open question is whether networks trained only on observed outcomes learn to stay consistent, and what makes them do so.
