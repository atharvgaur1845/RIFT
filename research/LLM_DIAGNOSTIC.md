# Do pretrained LLMs change their choice when only a rule changes?

Fallback 1 (F3) in the novelty audit. Written before any LLM was run on these items.

## Design

Every item starts from **standard rules**: `+`, `-`, `*` mean add, subtract, multiply (mod 10), assignment replaces, statements run top to bottom. The **altered** rules change exactly one clause.

| Factor | Levels |
|---|---|
| Item type | *Reversal*: the better program swaps. *Stable*: the better program stays the same, although a final value changes |
| Changed clause | operator, write mode, order |
| Rule side | standard, altered |
| Surface | *familiar* symbols, or *novel* symbols for the same operations |
| Rules shown | given, or omitted (familiar surface only; measures the default habit) |
| Program length | 2, 4 |
| Response mode | *direct* (answer only), *reason* (work first, then answer) |

The two programs differ from a common base by one edit each. Within an item, only the text of one rule changes between sides, plus the symbols between surfaces. The label of the correct program is balanced across items.

## Measures

- **Both-correct** on reversals. Always giving one letter, or ignoring the rules, scores 0%. Coin flips score 25%.
- **Side accuracy** on the standard and altered sides.
- **Habit rate:** among wrong stated final values under altered rules, how often the value equals the standard-rule value. Counted only where the two values differ. Reason mode only.

## Hypotheses

| ID | Statement | Falsified if |
|---|---|---|
| **L1 (primary)** | For operator changes, altered-side accuracy on reversals is lower with familiar than with novel symbols, beyond any gap on the standard side | The 95% interval of the difference in differences includes zero or has the opposite sign |
| L2 | Both-correct on reversals is lower than on stable items | Interval includes zero or has the opposite sign |
| L3 | Habit rate is higher with familiar than novel symbols for operator changes | Same |

L1 = (novel − familiar on the altered side) − (novel − familiar on the standard side). It is tested per model in reason mode, with Holm correction across models. Everything else is descriptive. Intervals use a paired bootstrap over items.

## Limits known in advance

- The novel surface removes the habit only for operators. Write mode and order keep a habitual reading on both surfaces.
- "mod 10" is itself unusual, and it applies on both sides.
- An interpreter solves every item. This is a diagnostic of rule use, not a practical task.
- Unparseable answers count as wrong and are reported separately, as are answers cut off by the token limit.
- Greedy decoding, one prompt wording. A second wording is needed before any strong claim.

## Log

- 2026-12-23: the first cluster job failed while starting vLLM, before any model answered (torch.compile was refused access to `nvcc`). Inference now runs in eager mode, and each model is loaded once for both modes. Items, prompts, decoding settings, measures and hypotheses are unchanged.
