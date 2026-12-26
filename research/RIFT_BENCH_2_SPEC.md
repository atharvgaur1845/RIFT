# RIFT-Bench 2: draft specification (2026-12-26)

**Draft, not built.** It is built only after the diagnosis, because the diagnosis decides which track matters.

## Item

A start state, a rule system, a shared program, a step k, two or more candidate instructions at k, and a goal. All branches are identical before k (checked with a second, independent interpreter). The model chooses a candidate; regret is the utility lost against the best one.

## Dimensions, varied separately

| Dimension | Values |
|---|---|
| Program length | 4, 8, 12, 16, 24, 32 |
| Dependency depth of the goal variable | 1, 2, 4, 8, 12, 16 |
| Delay from k to the first difference in the goal variable | 1, 2, 4, 8, 16 |
| Write mode | Overwrite, accumulate |
| Structure | Chain, fan-out, fan-in, independent |
| Rules | Fully given; partly given with example transitions |

Impossible combinations are left out and counted.

## Problems in the current DSL to solve first

1. **Four variables are too few** for fan-out and for distractors at 32 statements. At least 8 are needed.
2. **Too few rule families.** Six operators give 56 families (39 training, 6 validation, 11 test), and the test families have already been opened. A sealed test needs new operators.
3. **An unseen operator cannot be expressed.** Operators are learned embeddings. "Unseen operator defined in the prompt" needs its table or examples as input.
4. **Exact states make the choice trivial** (see `THESIS_V2.md`). The track with partly given rules is therefore the important one. It must contain evidence that separates the competing rules; otherwise the right answer is a distribution, and that is what is scored.
5. **Shortcuts.** Long random programs overwrite early effects: many branches end equal. Items are drawn by delay and depth, not by length alone. Every split reports a baseline that ignores the candidates and one that ignores the rules.

## Measures

Primary: regret at the longest horizon. Then: accuracy of the branch difference, state accuracy after each step, ranking, calibration, and the number of oracle calls. Regret is reported separately for items where both branch states are right, to separate prediction errors from decision errors.

## Splits

Length, dependency structure, rule composition, new operators, delayed effects, distractors: each reported alone. The final test set is generated once, hashed, and opened once.
