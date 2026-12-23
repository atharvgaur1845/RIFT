# Audit: what the reversal test contains and where the forward model fails

Exploratory. No training, no change to the falsification verdict. The test split had already been opened. Code: `research/probes/audit_e1.py`. Outputs: `experiments/results/audit/`.

## Summary

1. **The forward model's errors track computation depth, not neglect of the rules.** It is perfect when an outcome depends on one step and 52% correct when it depends on a chain of four.
2. **The reversal test mostly inherits this.** Both-correct falls from 100% to 65% as the chain behind the outcome grows.
3. **Seen and held-out rules give the same accuracy at every depth.** This split does not test composition of rules.
4. **More training helps a lot, least at depth 4.**
5. **The reversal test covers only 8 of 15 operator swaps,** from 11 operator families.

## Errors by depth

Depth is the longest chain of executed steps behind a value. State accuracy uses the deepest variable, on 40,000 new programs with held-out rules. E1 has 5 seeds; the pilots have one.

| Max depth | Share of programs | E1, held-out rules | E1, seen rules | 128k pilot | 1M pilot |
|---|---|---|---|---|---|
| 1 | 6% | 100.0% | 100.0% | 99.8% | 100.0% |
| 2 | 43% | 97.0% | 96.6% | 93.0% | 100.0% |
| 3 | 40% | 78.7% | 77.2% | 68.0% | 98.3% |
| 4 | 10% | 51.8% | 49.6% | 42.1% | 72.0% |

Both-correct on the confirmatory quads, by the deepest of the four outcomes:

| Depth | Quads | E1 | E3 | E4 | 1M pilot |
|---|---|---|---|---|---|
| 1 | 641 | 100.0% | 100.0% | 100.0% | 100.0% |
| 2 | 2,007 | 97.6% | 95.1% | 95.4% | 100.0% |
| 3 | 2,552 | 83.1% | 78.2% | 78.3% | 98.6% |
| 4 | 800 | 64.9% | 61.9% | 61.8% | 82.5% |

- Write mode matters: 97.4% state accuracy with overwrite, 73.2% with accumulate. Accumulate also makes chains longer, but it is harder at equal depth too (depth 3: 69% against 98% per variable).
- Crossed training loses at every depth from 2 up. Its profile lies between the 128k and 256k forward models, as if it had less data. This is a description, not an explanation.
- The 1M pilot also trained for 12,000 steps instead of 8,000, so data and training length are not separated.

## What the wrong answers look like

29,609 wrong states from the five E1 models.

- 91% have exactly one wrong variable.
- **77% of wrong values are off by an even amount** (44% if wrong values were uniform). The model often gets the parity right and the rest of the mod-10 value wrong.
- 4.5% of programs are failed by all five seeds. Independent errors would give under 0.01%. Failures depend on the program, not on the seed.

Each program was replayed with one deliberate fault to see which faults reproduce the wrong answer. The reference puts wrong values in the same variables, with offsets drawn from the model's own errors.

| Fault | Errors reproduced | Reference |
|---|---|---|
| Write mode flipped everywhere | 0.8% | 0.8% |
| Order flipped everywhere | 4.0% | 2.9% |
| An operator misread everywhere | 34% | 28% |
| Wrong operator at one step | 58% | 48% |
| Wrong source variable at one step | 56% | 43% |
| One step skipped | 20% | 17% |
| One step reads initial, not current, values | 18% | 13% |
| Two neighbouring steps swapped | 15% | 9% |

Ignoring the write or order rule explains almost nothing. The step-level excesses are small, faults overlap, and a match does not prove a cause. **No single fault type is identified as the source of the errors.** 18% of errors match no listed fault.

## What the reversal test contains

- No duplicates. Targets, symbol positions and directions of change are close to balanced. No family exceeds 18% of a clause kind.
- Among operator changes, 8 of 15 possible swaps occur, because only 11 operator families are held out. Missing: absdiff/max, absdiff/mul, absdiff/sub, add/min, add/mul, max/min, min/sub. Counts of the others range from 129 to 386.
- Clause kinds were balanced by design. In natural test pairs, operator changes are 15%, not 33%.
- Training primitives are roughly even (14–20%). The test pool has more min (24%) and less sub (10%).
- In 56% of single-rule comparisons the true utility gap is 1 or 2 units, so a small value error can flip the choice. Both-correct is 86% when the smaller gap is 1 and 92% when it is 4.

## Consequences

- F1's verdict stands. E3 and E4 are behind at every depth from 2 up.
- "Does the model use the rules?" and "can it carry out a long computation?" are mixed in the current metric. Any follow-up should report results by depth, or match depth across conditions.
- The LLM diagnostic compares familiar and novel symbols on the same items, so depth is matched for its primary contrast L1. L2 compares different items and may be confounded by depth. Depth should be reported there.
- A test of supervised intermediate states or recurrent execution would target the failure found here. It would be a study of serial computation, which has close prior work, and not of rule use as such.
