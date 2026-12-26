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
