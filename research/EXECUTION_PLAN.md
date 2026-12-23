# Execution plan

One integration lead merges. Each workstream owns its paths, and no other workstream edits them.

| Stream | Owns | Depends on | Done when | Status |
|---|---|---|---|---|
| Contract | `src/rift/schema.py`, `configs/` | This plan | Round-trip and validation tests pass | READY |
| A Literature | `research/LITERATURE_REVIEW.md`, `NOVELTY_AUDIT.md` | none | First-group appendices and code audited; foundational works read; search repeated | IN PROGRESS |
| B Oracle and data | `src/rift/{semantics,data}/`, `tests/oracle/` | Contract | Two interpreters agree; leakage tests pass; regeneration is byte-identical | BACKLOG |
| C Baselines | `baselines/`, `src/rift/generation/` | Contract, B | All baselines run on the frozen candidate sets | BACKLOG |
| D Model | `src/rift/{models,training}/` | Contract, B | E0–E5 train and resume from checkpoint | BACKLOG |
| E Decision | `src/rift/{planning,calibration}/` | C, D | Budgeted selection and selected-action calibration | BACKLOG |
| F Evaluation, paper | `src/rift/evaluation/`, `experiments/`, `figures/`, `paper/` | Contract | Every number traces to a manifest | BACKLOG |

C, D and E stay in BACKLOG until the falsification experiment needs them. A and F can run beside B.

## Interface contract

```text
RuleSystem    id, clauses{name: value}, hidden[clause], family_id
State         vars{name: int}
Intervention  id, kind, position, payload            -> valid | invalid(reason)
Query         id, state, rules, program, interventions[], goal, constraints[], horizon, split
Outcome       query_id, intervention_id, trajectory[], utility, violations[], status
Prediction    query_id, intervention_id, trajectory | utility, confidence, tokens, latency_ms
Quad          id, query_ids[2], intervention_ids[2], changed_clause, gaps[2]
Manifest      experiment_id, config, git_commit, dataset_hash, checkpoint, seed, machine, raw_results
```

- `Query` holds no oracle fields. Outcomes live in a separate file that the predictor code cannot open.
- `status` is one of factual, counterfactual, invalid, underspecified.
- Experiment id: `{stage}-{arm}-{split}-s{seed}-{config_hash8}`.
- A schema change needs a version bump and an entry in `DECISION_LOG.md`.

## Order

1. Fix the thresholds in `research/falsification.py`. **Before any training.**
2. Contract, environment lockfile and smoke test. Closes Stage 0.
3. Oracle, rule-system splits, leakage tests.
4. Pilot of E1 on one seed: can it learn the IID task, and how long does it take?
5. E0–E5 with 5 seeds, then apply `decide()`.
6. **GO:** pretrained-model phase on sharanga. **KILL:** switch to F3. **INCONCLUSIVE:** fix the named cause and rerun once.

## Venue

ICLR 2027 workshops are listed for 29–30 April 2027 with a suggested paper deadline of 1 February 2027. Both come from third-party pages, and no specific workshop has been confirmed.
