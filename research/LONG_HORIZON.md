# Longer programs: plan

Written before any model was trained. Follows `SERIAL_COMPUTATION.md`, where 4-statement programs became too easy to separate the arms.

## Question

Trained on programs of 2–8 statements, does a network that reuses its weights at each step still predict correctly at 12 and 16 statements, and does it do so better than one with separate weights per step?

## Arms

| Arm | Weights | Loss | Blocks at 8 statements | At 16 | Parameters |
|---|---|---|---|---|---|
| U | 16 separate blocks | Final state | 16 | 16 | 12.65M |
| US | 16 separate blocks | Final + state after each step | 16 | 16 | 12.65M |
| T | 2 shared blocks, looped | Final state | 16 | 32 | 1.60M |
| TS | 2 shared blocks, looped | Final + state after each step | 16 | 32 | 1.60M |

- US is the control the serial pilot lacked. There, the loop with state labels was only compared with a deep network without them.
- All arms read the state after step k from the state tokens after 2k blocks. With equal weights, T and U give the same outputs at 8 statements (tested). They differ only in sharing.
- On shorter programs T stops after one loop per statement, while U always applies 16 blocks. U never has less computation at a trained length.
- At 16 statements T applies twice as many blocks as U. **Running longer is what sharing makes possible, so this is part of the effect, not a control for it.** T is also scored with 8 loops to show how much comes from the extra loops.
- The number of loops is given (one per statement). The network does not decide when to stop.

## Data

- Training: 1,048,576 programs, split equally over lengths 2–8, training rule systems only. 16,000 steps, batch 1,024, one length per batch. All arms see the same batches in the same order.
- Evaluation: 20,000 new programs and 3,000 reversals at each of 4, 8, 12 and 16 statements.
- Positions: learned positions beyond 8 would be untrained, so a failure there would mean nothing. Two schemes are tried: a learned bias on the distance between statements, clipped at 7 (`rel`), or increasing positions drawn at random from 16 (`rand`). Both mark the first and last statement.

Checked before writing this, on validation rules: 64% of 16-statement programs have a chain longer than 8. Copying the start state is right 0.1% of the time and running only the second half 5%. Under overwrite, 13% of 16-statement programs end in one particular state, so constant answers gain ground there. Under accumulate it is 0.4%. The two are therefore always reported apart.

## Pilot: seed 0, validation rules

1. Train TS and US with each position scheme. Keep the scheme with the higher state accuracy averaged over both arms and over 12 and 16 statements.
2. Train T and U with that scheme.
3. If any arm is below 90% at 8 statements, repeat all four arms at learning rate 3e-4 and keep, for each arm, the rate with the higher accuracy at 8 statements.

The pilot chooses settings. It supports no claim about the arms.

## Confirmatory run: seeds 1–5, test rules

Run only if the pilot leaves the outcome open: at 16 statements, at least one arm between 5% and 95%, or a gap of at least 5 points between a shared and a separate arm.

- **Primary:** state accuracy (all four variables right) at 16 statements.
- **H1, sharing helps:** mean over seeds of (T + TS)/2 − (U + US)/2. Supported if it is at least 5 points and the 95% t interval over seeds is above zero.
- **H2, labels help:** the same for (US + TS)/2 − (U + T)/2.
- **Interaction:** (TS − US) − (T − U), with its interval. Descriptive.
- H1 and H2 are Holm-corrected.
- **"Extrapolates" is a separate claim about one arm:** at least 90% at 16 statements in all five seeds. An arm can win H1 and still fail this.
- Secondary: reversals both correct, accuracy by chain length and write mode, accuracy after each step.

The test rules were opened once, for the falsification run. These networks are new, but the project was shaped by that result, so the split is not fully untouched.

## Amendment, 2026-12-24: move to the cluster

Written after two pilot runs (TS and US with `rel`) had finished on the laptop and been read. The rules above are unchanged.

- The remaining runs go to a CPU node on the cluster, because the laptop overheated and the GPU queues are weeks long. All cluster runs use one kind of node and 32-bit floats. The two laptop runs used bfloat16.
- In the pilot, `rel` for TS and US ran on the laptop GPU and everything else on CPU. The position schemes are therefore compared across hardware. Data and batches are identical (checked by digest).
- `scripts/slurm/horizon_cpu.sbatch` applies the pilot rules in code and starts the confirmatory runs only if they call for it.

## Not covered

- Explicit instruction pointers and RIFT-Exec. They come after this result.
- Feeding the program back in at every loop, and learned stopping. If T fails at 16 while succeeding at 8, these are the first things to test.
- Novelty. Length generalisation in looped transformers is studied directly in arXiv 2609.33144 and 2604.07822, and recurrent decoding in 2610.07591. IPA-GNN (NeurIPS 2020) is the precedent for learned instruction pointers. A positive H1 would agree with this literature. The open part for us is changing rules and choices between interventions.

# Pilot, partial (2026-12-24): 2 of 6 runs

**Incomplete. No decision has been made from these numbers.** One seed, validation rules, `rel` positions, trained on 2–8 statements. T, U and both `rand` runs are queued on the cluster. Percent; source `experiments/results/horizon/pilot-rel-*/result.json`.

| Statements | TS: all four values right | US: all four values right | TS: reversals both correct | US: reversals both correct |
|---|---|---|---|---|
| 4 (trained) | 100.0 | 100.0 | 100.0 | 100.0 |
| 8 (trained) | 100.0 | 92.1 | 100.0 | 94.7 |
| 12 | 99.7 | 13.3 | 99.9 | 34.7 |
| 16 | 56.0 | 6.9 | 73.1 | 28.3 |

At 16 statements, overwrite and accumulate programs apart: TS 67.6 and 44.5, US 13.4 and 0.4.

Descriptive notes, to be checked against the remaining runs:

- TS stopped after 8 loops scores 8.8% at 12 statements and 5.1% at 16. It needs the extra loops, which the separate-weight network does not have.
- On 16-statement programs TS starts losing accuracy early (98.5% after step 5, 84.0% after step 10, 56.0% at the end). Programs whose chains are no longer than 8 are also affected (62.6% at length 8). Program length seems to hurt it, not only chain length.
- US is already below TS at 8 statements, a trained length. Part of the later gap may be weaker learning, not only weaker extrapolation.

# Stopped (2026-12-24): 5 of 6 pilot runs

The cluster job was cancelled on purpose. The work had moved away from the project's question, which is whether models foresee the consequences of their own actions, and looped length generalisation is already studied elsewhere. U was cancelled during training, so the pilot rules after the choice of positions were never applied, and there is **no verdict on H1 or H2**. The rule for positions picked `rand` (mean over 12 and 16 statements: 53.3 against 44.0 for `rel`).

All four values right, percent, seed 0, `rand` positions, validation rules:

| Statements | TS | US | T |
|---|---|---|---|
| 4 | 100.0 | 100.0 | 100.0 |
| 8 | 100.0 | 90.1 | 100.0 |
| 12 | 99.0 | 38.1 | 95.9 |
| 16 | 60.7 | 15.2 | 59.9 |

# Completed on 32-bit floats (2026-12-27)

`rel` TS and US were repeated and `rand` U was trained. The numbers, the position rule and the diagnosis are in `DIAGNOSTIC_EXPERIMENTS.md`. There is still no verdict on H1 or H2.
