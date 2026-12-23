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
- 2026-12-23: added a breakdown by chain length, before any model answered. The audit of the small models found that errors follow the longest chain of dependent steps (`AUDIT_E1.md`, on `main`). An item's chain length is the deepest of its four outcomes. Reported: accuracy per chain length, L1 per chain length (descriptive), and L2 with stable and reversal items compared within chain length. L1 is unchanged and stays primary; an operator change does not alter chain length. **If the plain and matched versions of L2 disagree, the matched one is used.** Counts at chain lengths 1/2/3/4: reversal 148/300/121/31, stable 166/292/128/14. Length 4 has too few items for conclusions.
- 2026-12-23, second amendment, before any model answered:
  - **More items for L1.** 200 operator reversals could detect only effects of about 9 to 19 points (80% power, first Holm step, per-item standard deviation 0.4 to 0.8). 600 were added, 150 at each chain length 1 to 4, all with 4-statement programs. With 800 the range is about 5 to 9 points. The assumed standard deviations are guesses, since no responses exist. The added items make L1 weight longer chains more than before.
  - **L1 now uses all 800.** L2, L3 and the cell tables use only the original 1,200 items, which are byte-identical. New `items.jsonl` hash prefix: `fc4b2be5ba0cf097`.
  - **Second prompt wording** for the 800 operator reversals in reason mode. It changes phrasing and puts the rules after the programs. It was written by the same author as the first, so it is a robustness check and not an independent replication. L1 on the first wording stays the only confirmatory test. If the second wording's interval includes zero or has the opposite sign, L1 is reported as wording-dependent.
  - **Values and choices are reported separately:** both final values correct; choice correct; and whether the choice follows from the model's own stated values.
  - Standard and altered sides are reported individually for both surfaces.

## What this study may claim

- PLSemanticsBench (ICML 2026) already shows that LLMs lean on familiar meanings when executing programs under altered semantics. **"LLMs follow habits rather than supplied rules" is not a contribution of this study.**
- The distinct question is about decisions: does a model change *which intervention it picks* when a supplied rule reverses their order, and are failures due to wrong values or to choices that do not follow from its own values?
- Written reasoning is output, not a view of internal computation. No claim about internal reasoning is made.
- A check on an external semantic-execution benchmark is still needed before submission. It has not been started.
