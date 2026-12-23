# Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-23 | Reject Candidate C as the headline method | SURE-Act publishes the same data design and loss |
| 2026-12-23 | Drop shared versus action-specific error analysis as a contribution | 2610.05550 and RAVEL cover it |
| 2026-12-23 | Primary: crossed rule × intervention counterfactuals (F1) | No prior work found that varies both; see the novelty audit |
| 2026-12-23 | Add a direct scorer as a mandatory arm | WRM argues it is at least as good as predict-then-choose |
| 2026-12-23 | Train from scratch first, on the local GPU | Removes pretrained priors; sharanga GPU queues may take weeks |
| 2026-12-23 | Code in sharanga home, large files in its scratch | Project owner's instruction |
| 2026-12-23 | GO needs a gain of 5 points, interval above zero and both-correct of 50%; KILL needs an upper bound under 5 points | Fixed before training |
| 2026-12-23 | Hold out whole sets of operator meanings, not single rule systems | Before training: the first split left validation with no write or order pairs, and relabelled copies would leak |
| 2026-12-23 | Budget: 262,144 executions, 8,000 steps, batch 1,024, 4 layers (3.2M parameters), lr 1e-3 | IID validation accuracy 87.3%, inside the 80–95% window. 1M gave 96.3%, 128k gave 76.8%; lr 5e-4 gave 79.4%. Took four pilots, not the one planned. Quads were not looked at |
| 2026-12-23 | Weight grid 0.3, 3, 30 for E2 and E4; E5 reuses the E4 weight | Equal trials for the two compared arms. E5 is exploratory |
| 2026-12-23 | Add weight 0.03 for E2 and E4 | Both were best at the lowest weight tried. Same extra trial for each |
| 2026-12-23 | Selection rule: highest validation both-correct per arm; baseline is the better of E1 and E2. Main seeds are 1–5, not the tuning seed | Fixed before the last tuning runs and before any test evaluation |
| 2026-12-23 | Note: identical E1 runs differ by about 1 point of IID accuracy (87.3% and 86.3%) | GPU training is not bitwise reproducible; data generation is |
| 2026-12-23 | **KILL F1.** Move to F3, the pretrained LLM diagnostic | E4 − E2 = −2.6 points (−4.4 to −0.8), below the 5-point threshold. See `RESULTS_FALSIFICATION.md` |
| 2026-12-23 | Report results by dependency depth from now on | Audit of E1: errors track depth, not neglected rules; seen and held-out rules are equally hard. See `AUDIT_E1.md` |
| 2026-12-24 | Serial pilot: A2 and A4 pass the filter, A3 fails. Do not run the confirmatory test at 4 statements; build a harder setting first | A4 is at 100%, so no larger gain can be measured. Twice the blocks alone gives +20.4 points. See `SERIAL_COMPUTATION.md` |

## Open

- Whether the practical claim rests on hidden clauses or on a costly oracle.
