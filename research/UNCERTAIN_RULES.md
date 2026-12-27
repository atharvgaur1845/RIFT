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
