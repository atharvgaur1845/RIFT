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
- Greedy decoding. One prompt wording is confirmatory; a second is a robustness check (see the log).

## Log

- 2026-12-23: the first cluster job failed while starting vLLM, before any model answered (torch.compile was refused access to `nvcc`). Inference now runs in eager mode, and each model is loaded once for both modes. Items, prompts, decoding settings, measures and hypotheses are unchanged.
- 2026-12-23: added a breakdown by chain length, before any model answered. The audit of the small models found that errors follow the longest chain of dependent steps (`AUDIT_E1.md`, on `main`). An item's chain length is the deepest of its four outcomes. Reported: accuracy per chain length, L1 per chain length (descriptive), and L2 with stable and reversal items compared within chain length. L1 is unchanged and stays primary; an operator change does not alter chain length. **If the plain and matched versions of L2 disagree, the matched one is used.** Counts at chain lengths 1/2/3/4: reversal 148/300/121/31, stable 166/292/128/14. Length 4 has too few items for conclusions.
- 2026-12-23, second amendment, before any model answered:
  - **More items for L1.** 200 operator reversals could detect only effects of about 9 to 19 points (80% power, first Holm step, per-item standard deviation 0.4 to 0.8). 600 were added, 150 at each chain length 1 to 4, all with 4-statement programs. With 800 the range is about 5 to 9 points. The assumed standard deviations are guesses, since no responses exist. The added items make L1 weight longer chains more than before.
  - **L1 now uses all 800.** L2, L3 and the cell tables use only the original 1,200 items, which are byte-identical. New `items.jsonl` hash prefix: `fc4b2be5ba0cf097`.
  - **Second prompt wording** for the 800 operator reversals in reason mode. It changes phrasing and puts the rules after the programs. It was written by the same author as the first, so it is a robustness check and not an independent replication. L1 on the first wording stays the only confirmatory test. If the second wording's interval includes zero or has the opposite sign, L1 is reported as wording-dependent.
  - **Values and choices are reported separately:** both final values correct; choice correct; and whether the choice follows from the model's own stated values.
  - Standard and altered sides are reported individually for both surfaces.
- 2026-12-24, third amendment, after an outside review and before any model answered. The queued jobs were held before they started, then cancelled. The 20,000 earlier prompts, the items and the primary test are unchanged (checked by hash in `tests/test_llm_run.py`).
  - **Models are now named.** Earlier versions did not name them. Main: Qwen2.5-3B-Instruct, Qwen3-8B (thinking off) and Qwen2.5-14B-Instruct, at the revisions in `src/rift/llm/models.json`. Holm correction always counts all three; a missing model counts as p = 1. Qwen2.5-7B-Instruct is used only to test the pipeline, on 32 separate items (`experiments/results/llm-smoke`), and is not a result.
  - **"Novel" symbols are not neutral.** `⊕`, `⊗` and `⊙` have uses in mathematics, and here `⊗` stands for subtraction although it often suggests multiplication. L1 therefore compares `+ - *` with one particular set of less common symbols. No claim is made that any symbol is unfamiliar to a model.
  - **Two made-up label sets (secondary).** The 800 operator reversals are also asked with `op_17 op_42 op_83` and with `dax wug fep`, in reason mode with the first wording. All six assignments of labels to operators are used equally often, overall and within each operator change. The first set contains digits, which could interfere with arithmetic; the second does not. Each gives its own L1 against the same familiar answers, so the three versions of L1 are not independent. Holm correction covers these six tests (two sets, three models) as a separate family. This adds 3,200 requests per model.
  - **Uncertainty over operator changes.** The 800 items test only 15 different operator changes (3 symbols, 5 new meanings each), with 28 to 73 items each. Three intervals are reported side by side: over items (the original), a bootstrap over the 15 changes, and a two-level model with a t interval. In simulations with these group sizes and an item standard deviation of 0.6, nominal 95% intervals covered the true mean at these rates:

    | SD between operator changes | Items | Bootstrap over changes | Two-level model |
    |---|---|---|---|
    | 0 | 94% | 91% | 97% |
    | 0.05 | 90% | 91% | 96% |
    | 0.1 | 76% | 91% | 95% |
    | 0.2 | 56% | 90% | 95% |

    The two-level model is the one used for the reading below. The 15 changes are every single-operator change from the standard rules within our six meanings, not a random sample of possible meanings.
  - **How L1 will be read.** The confirmatory test stays the item interval with Holm correction. If it passes but the two-level interval includes zero, the claim is limited to these items. If it passes but either made-up label set has an interval that includes zero or the opposite sign, the effect is reported as depending on the symbols chosen.
  - **Chain lengths.** The 800 are not equally split: 218, 243, 179 and 160 items at lengths 1 to 4. Only the 600 added items are.
  - **Runs can be interrupted.** Requests have fixed ids and are answered in fixed batches of 512, saved one batch at a time. A restarted run repeats an unfinished batch from its start. The run stops if over 25% of the first reasoning batch has no readable answer. Each model is one job. vLLM's compiled sampler is off, because it cannot be compiled on the cluster and greedy decoding does not use it.
  - **Saved for each model:** raw answers, model revision and file hashes, item and prompt hashes, token counts, token ids of each symbol, time per batch and host. Identical requests can still give slightly different text on different GPUs; the pipeline test measures how many answers differ between an interrupted and an uninterrupted run.
- 2026-12-24, after the first pipeline test, which failed before any model answered. The GPU was empty when the job started, but about 128 GB was in use by another program when the model was loaded. The runner now uses at most 64 GB on any card and at most 256 requests at once. If a run fails while another program holds memory on its GPU, the job goes back into the queue, at most 3 times. Items, prompts, measures and tests are unchanged.

## Running it

From `~/rift` on the cluster, after copying `src/rift`, `scripts/slurm` and the two item folders:

```bash
scripts/slurm/submit_llm.sh <partition> smoke qwen2.5-7b      # pipeline test, first
scripts/slurm/submit_llm.sh <partition> run qwen2.5-3b        # then one job per model
scripts/slurm/submit_llm.sh <partition> run qwen3-8b
scripts/slurm/submit_llm.sh <partition> run qwen2.5-14b
PYTHONPATH=src python -m rift.llm.analyse <results>/llm-v1    # after copying the answers back
```

The script checks model files, versions and items before it submits. To continue a crashed or stopped run, submit the same command again.

## What this study may claim

- PLSemanticsBench (ICML 2026) already shows that LLMs lean on familiar meanings when executing programs under altered semantics. **"LLMs follow habits rather than supplied rules" is not a contribution of this study.**
- The distinct question is about decisions: does a model change *which intervention it picks* when a supplied rule reverses their order, and are failures due to wrong values or to choices that do not follow from its own values?
- Written reasoning is output, not a view of internal computation. No claim about internal reasoning is made.
- A check on an external semantic-execution benchmark is still needed before submission. It has not been started.
