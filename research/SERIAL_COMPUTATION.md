# Serial computation pilot: plan

Written before any new model was trained. Separate from the LLM diagnostic: this asks whether small networks can carry out long dependent computations, not whether models follow rules.

## Question

The forward model E1 fails on long dependency chains (`AUDIT_E1.md`): 79% of states right at chain length 3, 52% at 4. Is that fixed by supervising intermediate states, by recurrent computation, by both, or only by more computation?

E1 already predicts final states without seeing intermediate ones. Hiding intermediate states is therefore not a new condition. Supervising them is.

## Arms

| Arm | Network | Loss | Block applications | Purpose |
|---|---|---|---|---|
| A1 | Transformer, 4 blocks | Final state | 4 | Baseline. Same as E1, whose seeds 1–3 are reused |
| A2 | Transformer, 4 blocks | Final + states after each step | 4 | Supervision alone |
| A1d | Transformer, 8 blocks | Final state | 8 | Compute control for the loops |
| A3 | 2 shared blocks looped once per statement | Final state | 8 | Recurrence alone |
| A4 | 2 shared blocks looped once per statement | Final + state after each loop | 8 | Both |
| R | Hard-wired execution cell | Final state | n/a | Reference only |

- A2 predicts the state after a statement from that statement's token. Nothing is fed back.
- A4 predicts the state after step k from the state tokens after loop k. Those tokens carry the computation forward.
- R is told which variables to read, which operator meaning applies and which statement is next. Only the update itself is learned. **If R wins, that shows the value of building in the interpreter, not a discovery about learning.** It is not compared for the decision below.
- Intermediate states are extra labels from the oracle. A2 and A4 use the same programs as the others but more supervision per program. This is stated with every result.
- Loss weight for intermediate states: 1, on the mean over steps. Not tuned.

Everything else is as in the falsification run: 262,144 programs of 4 statements, 8,000 steps, batch 1,024, learning rate 1e-3, same data and order per seed. Seeds 1–3.

## Measures

Evaluated on the **validation** rule systems with new programs. The test split has been opened and is not used here.

- **Primary:** state accuracy at chain length 3 or more.
- State accuracy by chain length, and by write mode with and without read-after-write and write-after-write.
- Both-correct on reversals, overall and at chain length 3 or more.
- Parameters, block applications and training time.

## Decision, per arm

An arm is worth a confirmatory run if, on the primary measure:

1. it beats A1 by at least 5 points on average and is ahead in all three seeds, and
2. for A3 and A4, the same holds against A1d.

Three seeds do not support a significance claim. This is a filter for what to test properly.

## Data against training length

The 1M pilot had more data and more steps than the 256k one. Two runs complete the 2 × 2: 256k with 12,000 steps, 1M with 8,000 steps. One seed (0), baseline network, descriptive.

## Not covered

- Longer programs. Statement positions 5–8 are never trained, so a test on longer programs would fail for that reason alone. It needs a new position scheme and new baselines.
- Novelty. IPA-GNN (NeurIPS 2020) and looped transformers already study recurrent execution. A positive result here is a reason to look closer, not a contribution.

# Results (2026-12-24)

Everything above this line was committed before training (a6b2881). Numbers come from `experiments/results/serial/report.json`. Means over seeds 1–3, in percent.

| Arm | Chain ≥3 (seeds 1, 2, 3) | Length 1 | 2 | 3 | 4 | Reversals both correct | Parameters | Training |
|---|---|---|---|---|---|---|---|---|
| A1 baseline | 74.3 (74.5, 78.9, 69.5) | 100.0 | 97.4 | 80.0 | 52.4 | 87.8 | 3.18M | 281 s |
| A2 state labels | 84.1 (86.6, 87.1, 78.5) | 100.0 | 98.0 | 89.6 | 62.8 | 92.6 | 3.19M | 280 s |
| A1d 8 blocks | 94.7 (97.3, 92.5, 94.4) | 100.0 | 99.8 | 97.6 | 83.7 | 97.6 | 6.34M | 557 s |
| A3 loop | 98.6 (95.8, 100.0, 100.0) | 100.0 | 100.0 | 99.6 | 94.8 | 99.4 | 1.60M | 552 s |
| A4 loop + state labels | 100.0 (100.0, 100.0, 100.0) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 1.60M | 553 s |
| R hard-wired (reference) | 100.0 (100.0, 100.0, 100.0) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 2.63M | 33 s |

## Decision

| Arm | Gain over A1 | Gain over A1d (seeds 1, 2, 3) | Outcome |
|---|---|---|---|
| A2 | +9.8, ahead in 3 of 3 | not required | **Pass** |
| A3 | +24.3, ahead in 3 of 3 | +3.9 (−1.5, +7.5, +5.6) | **Fail** |
| A4 | +25.7, ahead in 3 of 3 | +5.3 (+2.7, +7.5, +5.6) | **Pass, narrowly** |

- A4 has no errors left to remove, so +5.3 is the largest gain that was possible over A1d. The task is too easy to measure the advantage of looping.
- A3 fails because of seed 1. The other two seeds are at 100% without state labels. Three seeds cannot say how often a loop falls short without them.

## Reading

- **Most of the baseline's failure was too little serial computation.** Doubling the blocks, with the same data and loss, gains 20.4 points. A1d also has twice the parameters, but the loops do better still with half the baseline's, so parameter count is not the likely limit.
- State labels help the 4-block network but do not replace depth: A2 stays 10.6 points behind A1d, although it sees more labels.
- The loop runs once per statement, which matches how the programs are executed. That is a built-in advantage, not something the network discovered.
- R reaches 100% in 33 s of training because it is handed the interpreter.

## Data against training length (seed 0, baseline, chain ≥3)

| | 8,000 steps | 12,000 steps |
|---|---|---|
| 256k programs | 78.8 | 82.0 |
| 1M programs | 92.7 | 93.0 |

The earlier 1M gain came mostly from more data (+10.9 to +14.0), not longer training (+0.2 to +3.3). One seed.

## Are the perfect scores real?

`research/probes/check_serial.py` tested the A1d, A3 and A4 models on 40,000 programs from an unused seed (`leak_check.json`):

- Correct answers came from a second executor written for this check. It agrees with the oracle on every program.
- A4 again scores 100% in all three seeds.
- With rules shuffled between programs, A4 matches the original answers 5.9% of the time, exactly as often as shuffling leaves the answer unchanged. It gives the right answer for the shuffled rule on at least 99.99%. It does use the rule.
- Training and validation share no rule systems and no operator families. No state–program pair was seen in training.

## What follows

- The verdict on crossed training (`RESULTS_FALSIFICATION.md`) stands for the 4-block network it was tested on. It has not been tested on networks that can solve the task.
- With 4-statement programs this environment is solved by known methods. More runs at this size, including a confirmatory one for A4, would mostly measure the ceiling. A harder setting has to come first: longer programs with a new position scheme.
- Nothing here is new as a method; see "Not covered". These are validation-rule results from three seeds, not a significance claim.
