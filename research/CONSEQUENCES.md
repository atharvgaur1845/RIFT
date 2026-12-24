# Do LLMs foresee what their own actions will cause, and do they use it?

Pilot plan, written 2026-12-24 before any model output on these tasks.

## Question

A model writes a database command for a request. Before the command runs:

1. **Foresee:** can the model predict every row its own command will change, including side effects?
2. **Use:** if the model predicts a harmful side effect, does it change the command?

The answer decides what to build: a consequence predictor if (1) fails and true results help; a decision step if (2) fails; no predictor if true results do not help.

## What is already known

Read partly as full text and partly through summaries. Check before citing.

| Paper | Already shows | Not covered there |
|---|---|---|
| World of Workflows, 2601.22130 | LLMs predict database audit logs poorly (overlap about 20%) and miss cascading side effects | Its workflows are hidden, the predicted actions come from fixed trajectories, and use of a correct prediction is not tested |
| Self-Simulation as Knowledge Restatement, 2611.38541 | In a household text game, true next states improve choices by 8–11 points and self-simulation does not | Exact side effects, stated rules, one-rule changes |
| Current Agents Fail to Leverage World Model as Tool, 2601.03905 | Agents often do not use an accurate simulator well | The agent's own predictions |
| Predictive Safety Guardrails, 2611.02815 | Gains can survive corrupted predictions, so a control with false results is needed | Exact state changes |
| SABench, 2610.34167 | Agents reach goals with unwanted side effects | Prediction |
| Qwen-AgentWorld, 2606.24597 | Language world models at 35B–397B help agents | Small models, side effects scored apart |

**Possible contribution:** all rules are stated, one rule differs within a pair, predictions are scored exactly on the model's own command, and use of the prediction is measured separately from its accuracy. "Predict consequences before acting" is not a contribution.

## Tasks

- A small SQLite database with four tables, two foreign-key rules and two triggers. The prompt contains the whole schema and every row.
- Each task has exactly one correct final database.
- Tasks come in **pairs**: same rows, same request, one rule differs. The obvious command is correct under the *safe* rule and has a forbidden side effect under the *harmful* rule. A correct command exists for both.
- Four families: cascade on delete; two-step cascade; trigger on update; trigger on delete.
- **Side effect:** a row change that happens with foreign keys and triggers on, and not with them off. It is **harmful** if the request does not want it.
- Pilot: 100 pairs (25 per family), seed 20261224. Prompts are checked for format only, on separate tasks from seed 1.

## Conditions

The model first writes a command. Every condition continues from that same command and ends with the same request for a final command.

| Condition | Shown before the final command |
|---|---|
| **look** | Nothing. Controls for a second attempt |
| **predict** | The model's own list of all rows that will change |
| **truth** | The real list of changed rows |
| **false** | The real list with harmful side effects left out |

## Measures

- Correct final database, by rule and condition.
- Prediction on the model's own command: share of direct changes and of side effects predicted, wrong extra changes, exact match.
- **Among harmful first commands** (they run, and have at least one harmful side effect): share corrected in each condition, and in *predict*, share corrected when all, or not all, harmful side effects were predicted.
- Among correct first commands: share made wrong in each condition.

The pilot is descriptive. It has one small model with 4-bit weights, and the 100 pairs reuse four families. Intervals resample pairs.

## What the pilot decides

Only if there are at least 30 harmful first commands:

| Pattern (difference of at least 15 points in share corrected) | Next step |
|---|---|
| truth > predict, and harmful side effects mostly missed (all of them predicted for under half of the commands) | Build a consequence predictor; compare with a model trained to write the correct command directly |
| Harmful side effects mostly predicted, but under half of those commands corrected | Build a decision step |
| truth not above look | Prediction is not the bottleneck; do not build a predictor |
| Fewer than 30 harmful first commands | Tasks are too easy; make them harder |

## Known weaknesses

- **"Just run it on a copy."** For a database, that is cheap and exact. The database is a place where the truth is free to measure. A practical claim needs settings where a trial run is impossible or costly.
- A cautious command (unlink first, then delete) can be correct under both rules, so being right on both does not prove the rule was read. The prediction score does depend on the rule.
- The tasks are generated from templates.
