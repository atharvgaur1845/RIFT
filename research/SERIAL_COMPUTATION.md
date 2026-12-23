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
