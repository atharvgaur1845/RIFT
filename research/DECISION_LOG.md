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

## Open

- Whether the practical claim rests on hidden clauses or on a costly oracle.
