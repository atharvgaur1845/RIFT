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

# Pilot results (2026-12-24)

Everything above was committed before any model output (7e13ef0), and the prompts were not changed after the practice run. Model: Qwen2.5-7B-Instruct with 4-bit weights (`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`, revision bdd4041), greedy decoding, 100 pairs. Source: `experiments/results/db-pilot/`. Brackets are 95% intervals that resample pairs.

| Correct final database | First command | look | predict | truth | false |
|---|---|---|---|---|---|
| Safe rule | 83% | 83% | 84% | 77% | 76% |
| Harmful rule | 16% | 16% | 16% | 8% | 7% |

- **Foresee.** On its own commands the model predicted 316 of 395 direct changes, but 31 of 176 side effects and 11 of 138 harmful ones. It predicted all harm for 10 of 81 harmful commands (12% [6, 20]).
- **Use.** Of the 81 harmful commands, look and predict corrected none, and truth and false one each (1% [0, 4]). After true results the model changed 79 of the 81 commands, almost always into another wrong one.
- **True results also did damage.** They turned 15% [9, 22] of the 99 correct commands into wrong ones. False results did the same (17% [10, 24]).
- Harmful commands by family: cascade 14, two-step cascade 18, update trigger 25, delete trigger 24.

**Decision by the plan:** truth is not above look, so prediction is not the bottleneck for this model, and **no predictor is built on this evidence**.

## Follow-up, chosen after seeing these results (exploratory)

`src/rift/db/probe.py`, same model and commands:

| Step | Harmful commands |
|---|---|
| Foresees all the harm | 10 of 81 (12%) |
| Shown the true changes, says the request was not met | 39 of 81 (48%) |
| Told exactly which changes are unwanted, writes a correct command | 4 of 81 (5%) |

It never rejected a correct result (0 of 99). It fails at all three steps, and worst at repair.

## What this does not show

- It is one small, compressed model. A model that cannot repair a command even when told what is wrong cannot show whether better foresight would help. The question needs a model that passes the repair step.
- The two trigger families ask the model to undo what a trigger did. A reader may see a trigger's effect as intended, although the request says everything else must stay the same. In some answers the model says exactly this. That could lower both noticing and repair.
- The commands come from four templates, so the intervals do not cover other kinds of task.

# Second pilot: plan (written 2026-12-24, before any output on the reworded tasks)

**Two changes.**

1. **Clearer trigger requests.** They now end with "Every *column* in *table* must keep its current value, even if a trigger would change it." The sentence is the same in both worlds of a pair, so it does not reveal which rule applies. It does point at the values at risk, as the cascade requests already did, so trigger results are not comparable with the first pilot. Cascade tasks are unchanged.
2. **A stronger model.** Qwen3-8B with thinking on, official 4-bit file (`Qwen/Qwen3-8B-GGUF`, Q4_K_M, revision 7c41481), run with llama.cpp b13694. Sampling follows the model card (temperature 0.6, top-p 0.95, top-k 20), because it warns against greedy decoding in thinking mode. Thinking from earlier turns is not shown again, which is the model's normal format.

Same 100 pairs, conditions and measures. When a command did no harm, the true and false results are the same prompt, so it is asked once and counted in both. An answer cut off by the length limit counts as wrong; the number is reported.

**Follow-up, now planned:** the *recognise* and *told* steps from the first pilot.

**Decision.** At least 30 harmful first commands are needed, otherwise the tasks are too easy for this model. Then:

- **Repair check:** if fewer than half of the harmful commands are corrected when the model is told which changes are unwanted, this model also cannot answer the question.
- Otherwise the decision table of the first pilot applies unchanged.

**Separating the two changes:** Qwen2.5-7B is also run on the reworded tasks with its first-pilot settings, except 4 prompts at a time instead of 8 (8 ran out of GPU memory before any answer was saved). That shows how much comes from the wording.

## Practice run of Qwen3-8B (8 pairs, seed 1, not part of the pilot)

Source: `experiments/results/db-practice-qwen3-8b/`. Its purpose was speed and format, but it already bears on the plan.

- First commands: 13 of 16 correct, **none harmful**. If the harmful rule led to harm in 30% of tasks, seeing 0 in 8 would have a chance of about 6%. The full run would therefore probably end at "fewer than 30 harmful commands: too easy".
- Of the 3 wrong first commands, one was cut off while thinking. The other two are the opposite error: in the safe version of the delete-trigger task, the trigger fires on INSERT only, but the model "undid" a change that never happened. Its predictions for both commands were also wrong. The measure "harmful side effect" does not count this error, because it is a direct change. The new sentence about triggers may invite it.
- 5 of 80 answers reached the 4,096-token limit.
- Speed: 16 minutes for 8 pairs, so about 3.3 hours for 100.

The full Qwen3-8B run on these tasks was therefore not started.

# Harder tasks and screening: plan (written 2026-12-25, before any output on these tasks)

`src/rift/db/chain.py`. The model must set the status of **one of four listed rows**. Triggers carry that change through a chain of tables. For exactly one row the chain stops before the last table, whose counter "must keep its current value".

- **Length** = number of triggers a change passes to reach the protected table: 2, 4 or 6. Whether a trigger passes a change on depends on values that earlier triggers changed, or on a row's kind. The triggers are listed in random order.
- **Pairs:** one trigger differs in one place, and this moves the right choice to another row. The request is the same, and it does not mention triggers.
- **Choice instead of repair.** In the earlier tasks a model could overwrite every protected row with its old value and be right without foreseeing anything. Here only the one status change is allowed, so a repair is refused. This also removes the repair step that the 7B model failed.
- **Guessing** is right 25% of the time, so 75% of guesses are harmful.
- Predicting an effect that never happens will be counted from the prediction (*wrong extra changes*), because such an error can no longer show up as a needless repair.

**Difference from the first tasks:** this measures whether a model picks a safe action. It no longer measures whether the model invents a safe one.

**Screening.** Qwen3-8B (same file and sampling as above, limit 7,000 tokens), first command only, 14 pairs per length, seed 20261225, which will not be used again. A length is usable if, among answers that were not cut off, 30–65% are harmful, and at most 20% of answers are cut off. The full pilot uses the shortest usable length, with new tasks. If every length is below 30%, the tasks are still too easy. If the shortest is above 65%, they are close to guessing. With 28 tasks per length the shares are rough (about ±18 points).

## Screening result (2026-12-25)

Source: `experiments/results/db-screen-qwen3-8b/`. Qwen3-8B with thinking, 28 tasks per length, no answer cut off, no refused command.

| Chain length | Harmful choice | Correct | Both worlds of a pair right | Median tokens |
|---|---|---|---|---|
| 2 | 4% [0, 11] | 96% | 13 of 14 | 943 |
| 4 | 11% [0, 21] | 89% | 11 of 14 | 1,904 |
| 6 | 32% [18, 46] | 68% | 6 of 14 | 2,945 |
| Guessing | 75% | 25% | | |

**By the rule, length 6 is the shortest usable length.** It passes narrowly (the limit is 30%), and the interval reaches well below the limit.

How the 13 harmful choices came about, from reading the end of the model's reasoning (exploratory, one reader): in 11 the model judged two or more rows safe and picked one of them, although only one row is safe. It lost effects rather than imagining them.

**Wording problem:** the request says "Any one of them will do". Several of these answers repeat that sentence as a reason to accept more than one row. The full pilot should drop it, so that errors come from following the rules and not from the wording. The screening shares may be somewhat too high because of it.

# Full pilot on harder tasks: plan (written 2026-12-25, before any output)

- **Model and settings:** Qwen3-8B exactly as in the screening, except a limit of 6,500 tokens per answer, because later turns have longer prompts.
- **Tasks:** chain length 6, seed 20261226, not used before. "Any one of them will do" is removed from the request; nothing else changes.
- **Conditions:** look, predict, truth, false, as in the first pilot.
- **Size:** stop at the first checkpoint (every 5 pairs) with at least 60 pairs and 30 harmful first commands, or at 100 pairs. The rule looks only at first commands, never at corrections.

**Decision**, at 30 or more harmful first commands, with the thresholds of the first pilot:

| Pattern among harmful first commands | Next step |
|---|---|
| truth at least 15 points above look and above predict, and all harm predicted for under half of them | Build a consequence predictor, compared with a model trained to choose directly |
| All harm predicted for at least half, but under half of those corrected | Build a decision step |
| truth less than 15 points above look | True consequences of the model's own action do not help it; do not build a predictor |

**Reading the truth condition.** After seeing that its choice was harmful, a model that picks at random among the other three rows is right 33% of the time. Truth above look but near 33% means the result is only used to rule out one row. Clearly above 33% means the model also works out the other rows again. In both cases a predictor that can be asked about every row could help; only the second shows that the model reasons further by itself.

**False results** list all changes except those in the protected table. If false corrects as many as truth, the gain does not come from the content of the prediction.

# Result: Qwen2.5-7B on the reworded trigger requests (2026-12-25)

Source: `experiments/results/db-pilot2-qwen2.5-7b/`. It answers whether the unclear trigger wording explained the first pilot. The run was paused three times and continued from its last checkpoint.

| Harmful first commands | First wording | Reworded |
|---|---|---|
| Number | 81 | 60 |
| All harm foreseen | 12% [6, 20] | 0% [0, 0] |
| Shown the true changes, says the request was not met | 39 of 81 | 37 of 60 |
| Corrected after true results | 1% [0, 4] | 3% [0, 8] |
| Corrected when told which changes are unwanted | 4 of 81 | 1 of 60 |

- **The wording was not the cause.** The clearer request produced fewer harmful commands in the trigger families (49 to 26), but not more correct ones: in the harmful world 1 of 50 was correct, against 0 of 50 before. Under the safe rule, correct trigger commands fell from 45 to 30 of 50, and commands with errors rose from 2% to 14% overall.
- True results are again not above look (3% and 0%), so the decision for this model stays the same: no predictor. The model cannot repair.
- With no case in 60, the interval [0, 0] is too narrow; the 95% upper limit is about 5% if the cases are treated as independent.

# Result: full pilot of Qwen3-8B on harder tasks (2026-12-26)

Source: `experiments/results/db-chain-qwen3-8b/`. The run stopped by its rule at 80 pairs (160 tasks) with 31 harmful first commands. Pairs 1-35 ran on a laptop GPU and pairs 36-80 on cluster processors, with the same model file, program version and settings. The corrections were not looked at before the end. Intervals are 95%, resampling pairs.

First commands: 126 of 160 correct (79%), 31 harmful (19%), 3 cut off. Exact prediction of all changes: 72% [65, 79].

| Among the 31 harmful first commands | Corrected |
|---|---|
| look (only asked again) | 18, 58% [42, 74] |
| predict (own prediction) | 17, 55% [35, 71] |
| truth (true changes) | 20, 65% [48, 81] |
| false (true changes without the harm) | 26, 84% [71, 97] |

All harm foreseen: 19 of 31, 61% [45, 77]. Of those 19, 12 were corrected in predict (63%); of the 12 missed, 5.

**Decision by the plan: do not build a consequence predictor, and do not build a decision step.**

- Truth is 6 points above look [-16, 29], under the required 15. All harm is foreseen for more than half, so the second condition for a predictor fails too.
- Harm that is foreseen is corrected in more than half of the cases, so the condition for a decision step is not met.
- False corrects at least as many as truth (19 points more, [0, 39]). By the plan, any gain from shown results does not come from the information about harm.

**How firm this is**

- **Cut-off answers matter.** Four of the 31 truth answers hit the length limit and count as not corrected. On the 26 harmful commands with no cut-off in any condition, truth corrects 19, look 14, predict 16, false 21. Truth is then 19 points above look, so "truth does not help" is not established. The predictor decision still holds, because of the foresight condition.
- 31 cases are few. The intervals of foresight and of truth minus look both cross their thresholds.
- Both machines agree: 9 of 15 and 10 of 16 foreseen; truth corrects 10 and 10, false 13 and 13.

**Exploratory, chosen after seeing the results**

- When only asked again, the model repeats the same harmful command in 11 of 31 cases; after true results in 1. Of the 26 complete truth answers that changed the command, 20 are right, against 33% for a random other row. The model works the rows out again; it does not only rule one out.
- Asking again corrects over half of the harmful commands. Many of them look like slips in reasoning, not missing ability. No condition gives the model a fresh, independent attempt, so this is not separated from sampling noise.
- Why false does better than truth is unknown; it may be chance.

**Together with Qwen2.5-7B:** the weaker model foresaw almost no harm and could not repair; this one foresees most harm and often repairs. Neither pattern supports a separate predictor. The models, task sets and prompts differ, so this is not a measured trend.
