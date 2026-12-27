# Why do long rollouts fail? (plan written 2026-12-26, before any of these runs)

## Networks

| Name | Sees at each step | Passed to the next step | Supervision |
|---|---|---|---|
| G1: TS, T (existing) | Whole program | Hidden state of all tokens | TS every step, T the last |
| US, U (existing) | Whole program, separate weights per step | Hidden state of all tokens | US every step, U the last |
| G2: `state` | State, rule, current instruction | Decoded state | Every step, from true states |
| G4-like: `hidden` | Same | Hidden state tokens; the decoded state is only read out | Every step, through the rollout |

- `state` and `hidden` have identical parameters (1.6M, two blocks). They see the same programs in the same order as G1. They differ in what is carried **and** in how they are trained, since a carried hidden state can only be learned through a rollout.
- **Given, not learned:** both receive the current instruction, so finding it and applying the execution order is done for them. A win over G1 is therefore not evidence of a better network. It shows what remains hard once that work is removed.
- `hidden` follows the idea of State-Readout Decoupling (2612.36436). It is not a reproduction: that work uses a GRU on image latents.
- G3, a recurrent carrier that sees all future actions, is not built yet. G1 is close to it.

## Measurements

5,000 new programs at each of 4, 8, 12, 16, 24 and 32 statements, validation rules, all four values right.

- **True refresh, every k = 1, 2, 4, 8 steps, or never.** k = 1 is teacher forcing, never is free running.
- **Own restart, every k steps.** The network starts again from its own decoded state and sees only the next k instructions. No oracle is used.
- **Compounding** = teacher-forced minus free-running accuracy at the last step.
- Accuracy by chain length, write mode and rule family.

Own restart separates two explanations that true refresh confuses. Refreshing G1 also shortens the program it reads, so a recovery alone does not show that state errors were the problem.

| Pattern at 16 statements | Diagnosis |
|---|---|
| Own restart every 8 within 5 points of true refresh every 8, and both at least 15 above never | Reading a long program fails; the state it carries is fine |
| True refresh at least 15 above own restart | State errors compound |
| Teacher forcing below 95% | Single transitions are not learned |
| None of these | Unresolved; no architecture work |

## Expected, stated in advance

- TS is right on 100.0% of 8-statement programs, so restarting it every 8 steps should nearly solve 16. This follows from existing numbers and is a check, not a discovery.
- `state` should be near 100% at every length. There are few distinct transitions, and a hard-wired cell already reached 100% at 4 statements.
- `hidden` is open: it may drift beyond the 8 steps it was trained on.

**If `state` reaches at least 99% at 32 statements, this DSL with full rules has no compounding problem left to solve.** Then Thesis C and BPPS have no support here, and the next step is a task where transitions are uncertain (`RIFT_BENCH_2_SPEC.md`), not a new network.

## Limits

- One seed, validation rules. This pilot can redirect work; it supports no claim. A claim needs at least five seeds.
- Validation has 6 rule families, too few for an interval over families. Results per family are reported instead.
- Networks with `rand` positions have 16 slots, so longer segments are not scored for them.
- G1 trained on 2 or more statements; one-statement segments (k = 1) are outside its training range.
- U and T have no supervised read-out before the end, so only their last step is interpreted.
- Compute: at 16 statements TS applies 32 blocks to 25 tokens, US 16 blocks to 25 tokens, and the one-step networks 32 blocks to 10 tokens. The roadmap's matched-compute controls (0.2) are not run yet.

## Pilot completion (roadmap 0.1)

`rel` TS and US are repeated with 32-bit floats and `rand` U is trained, seed 0, in new folders. The old results stay. Then the position rule of `LONG_HORIZON.md` is applied to 32-bit runs only. If it now picks `rel`, T and U are also needed with `rel`.

# Results (2026-12-27)

One seed, validation rules, 32-bit floats, 5,000 programs per length. Cluster job 519157; sources are the `diagnosis.json` files under `experiments/results/`. Percent of programs with all four values right. The last column applies the decision table above, row by row and unchanged.

| Network | 16: teacher forced | 16: true refresh every 8 | 16: own restart every 8 | 16: never | 32: never | 32: own restart every 8 | Rule outcome at 16 |
|---|---|---|---|---|---|---|---|
| TS, `rel` | 67.8 | 100.0 | 100.0 | 91.1 | 1.2 | 100.0 | Single transitions not learned |
| TS, `rand` | 99.4 | 100.0 | 100.0 | 59.7 | – | 100.0 | Reading fails |
| T, `rand` | 100.0 | 100.0 | 100.0 | 61.1 | – | 100.0 | Reading fails |
| US, `rel` | 94.6 | 93.1 | 87.1 | 7.3 | 0.7 | 80.4 | Single transitions not learned |
| US, `rand` | 97.1 | 90.2 | 82.3 | 14.7 | – | 72.4 | Unresolved |
| U, `rand` | 100.0 | 96.0 | 92.7 | 34.1 | – | 86.6 | Reading fails |
| `state` | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | No failure |
| `hidden` | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | No failure |

**1. The stop condition is met.** `state` is right on 100% of 32-statement programs, four times its longest training length, for every validation family and both write modes. As stated in advance, this DSL with full rules leaves no compounding problem to solve. It gives no support for Thesis C or BPPS. The next step is a task with uncertain transitions, not a new network.

**2. `hidden` does not drift either.** It also reaches 100% at 32 statements. Carrying a hidden state or a decoded state makes no difference here. Both networks are handed the current instruction, so this is not evidence that they are better than G1.

**3. Looped networks fail when run past their training length, not because their decoded states are wrong.** Restarted from their own decoded state every 8 statements, T and TS are right on 100% of programs at 16, 24 and 32 statements. Run straight through, `rel` TS falls to 3.6% at 24. The formal rule fires for T and TS with `rand`. It does not fire as "reading fails" for `rel` TS at 16, because that run still scores 91.1% there and the margin is below 15 points; at 24 and 32 statements the same pattern is far beyond it.

A limit of this test, noticed after the run: a restart shortens the program, cuts the number of loops and clears the hidden state, all at once. The table calls this "reading fails", but it cannot separate a program that is too long from too many loops or a drifting hidden state.

**4. Separate-weight networks are less clear.** Restarts recover most of the loss, but own restart stays 3 to 8 points below true refresh. These networks already make errors on 8 statements, and those errors add up over segments.

**5. "Single transitions not learned" for `rel` TS and US is not trustworthy.** Networks of the G1 kind never saw a one-statement program in training (see Limits). The same networks restarted every 2 statements are at 100%.

## A warning about single seeds

`rel` TS scored 56.0% at 16 statements on the laptop (GPU, bfloat16) and 91.6% here (CPU, 32-bit). Seed, data and batches are the same. Accuracy at 4 and 8 statements is identical. Numerics or hardware alone moved the headline number by 35 points, so accuracy beyond the training length from one run should not be used to rank arms.

## Position rule, 32-bit runs only

Mean over TS and US at 12 and 16 statements: `rel` 53.9, `rand` 53.3. The rule picks `rel`. It picked `rand` before, so T and U with `rel` are now formally missing. They have not been run. The gap is 0.6 points, far smaller than the 35-point difference between two runs of the same arm, so the choice carries little information. H1 and H2 still have no verdict.
