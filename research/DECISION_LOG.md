# Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-23 | Reject Candidate C as the headline method | SURE-Act publishes the same data design and loss |
| 2026-12-23 | Drop shared versus action-specific error analysis as a contribution | 2610.05550 and RAVEL cover it |
| 2026-12-23 | Primary: crossed rule × intervention counterfactuals (F1) | No prior work found that varies both; see the novelty audit |
| 2026-12-23 | Add a direct scorer as a mandatory arm | WRM argues it is at least as good as predict-then-choose |
| 2026-12-23 | Train from scratch first, on the local GPU | Removes pretrained priors; sharanga GPU queues may take weeks |
| 2026-12-23 | Code in sharanga home, large files in its scratch | Project owner's instruction |

## Open

- Thresholds in `research/falsification.py`.
- Whether the practical claim rests on hidden clauses or on a costly oracle.
