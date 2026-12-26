# Research objective, version 2 (2026-12-26)

The full roadmap is in `ROADMAP_V2.md`. This page fixes the objective, records what is already known, and corrects the roadmap where the repository says otherwise.

## Objective

Build and evaluate predictors that keep what is specific to each candidate action accurate for long enough to choose the right action. The primary measure is **decision regret at long horizons**. The accuracy of the difference between two branches explains it. Next-state accuracy alone is not a result.

This is a working formulation, not a claim of novelty.

## What is known

| Finding | Source | Strength |
|---|---|---|
| Crossing rules with interventions in training does not help (F1) | `RESULTS_FALSIFICATION.md` | Five seeds; retired |
| At 4 statements, a loop with intermediate states solves the task | `SERIAL_COMPUTATION.md` | Three seeds |
| A hard-wired one-step cell also reaches 100% there | same, arm R | Three seeds |
| Trained on 2-8 statements, looped networks fall to about 60% at 16 | `LONG_HORIZON.md` | One seed, validation rules |
| Qwen3-8B foresees all harm of its own harmful commands in 61% [45, 77] of cases; true results correct them 6 points more often than asking again [-16, 29] | `CONSEQUENCES.md` on `exp/consequences` | 31 cases, one task type |

The last result matters here. On those database tasks a better predictor was **not** the missing part. This track asks a different question, about small networks trained from scratch, and its results must not be presented as an explanation of what language models do.

## Corrections to the roadmap

- **Pilots.** Five of six finished on the cluster, not two. `rand` TS, US and T ran on processors with 32-bit floats; `rel` TS and US ran on the laptop with bfloat16; `rand` U was cancelled during training.
- **Position rule.** It was applied across the two kinds of hardware and picked `rand` (53.3 against 44.0). It is applied again after `rel` is repeated with 32-bit floats.
- **Program visibility.** The roadmap is right: every loop sees the whole program. The networks were never shown to have learned s' = F(s, a, r).

## Gate

No new architecture before the diagnosis in `DIAGNOSTIC_EXPERIMENTS.md` names the failure. BPPS needs evidence that branch-specific information is lost **while states are still accurate**.

In this DSL that is hard to obtain. The state is fully observed, discrete and deterministic: if both branch states are predicted exactly, their difference is exact and the choice is right. A branch problem separate from a state problem can only appear where states are uncertain or partly observed.
