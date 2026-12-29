# Research dossiers (2026-12-29)

Purpose: choose a problem for a main-conference paper. No method is proposed for its own sake, and nothing here has been measured by us. RIFT code is treated as tooling, not as the topic. This replaces `PLAN_V3.md` as the main line.

**Status: first pass.** Each entry is marked with how it was read. **[P]** = full text downloaded, selected passages read. **[A]** = abstract or search summary only. No paper has been read end to end yet, so the 15–25 full readings asked for are still to do for the chosen direction.

## Decision

| Dossier | Verdict | Reason |
|---|---|---|
| A. Causal mechanisms | **Continue, with a narrower question** | Two published results disagree, and we found nobody who has resolved it |
| B. Experiments when every model is wrong | **Stop** | Done by an ICLR 2027 conference paper |
| C. Prediction against decision quality | **Stop** | At least eight papers in the second half of 2026 make the central claim |

**ICML 2027 (abstract 14 January, paper 22 January): do not submit.** No existing RIFT result is strong enough. The best ones are a one-seed diagnosis on synthetic programs, an unresolved comparison with three seeds, and 19 of 31 harms foreseen by one language model.

---

# Dossier A: which internal evidence predicts behaviour on new inputs?

**Question.** When we look inside a network using only familiar inputs, does causal evidence (what changes when we intervene) predict behaviour on unfamiliar inputs better than observational evidence (what we merely see)? When, and why?

## The disagreement

| | Huang et al., ICML 2025, 2505.11770 [P] | Li et al., BlackboxNLP 2026, 2507.06445 [P] |
|---|---|---|
| Finding | Causal features are the more robust predictors out of distribution | Attention patterns predict the out-of-distribution rule even when ablation shows they *suppress* it |
| Predicts across | inputs, mainly within one language model | 270 small transformers, all perfect on familiar data |
| Did not test | many independently trained models | causal measures as competing predictors |

An ICML 2026 position paper (Joshi et al., 2602.16698 [P]) argues that causality is key for such claims to generalise. It lists as open whether transport criteria can predict, *before* an edit, which distributions it will generalise to. Li et al. argue that prediction and causal faithfulness are separate goals. Li et al. cite Huang et al. and note the contrast; they do not resolve it.

**A clue already in the data.** In Li et al.'s own held-out test, their pattern rule falls from 0.85 to 0.73 AUROC when the training settings are new. Hyperparameters alone fall from 0.95 to 0.54. No causal predictor was scored.

## Central hypothesis (can be false)

> Observational evidence predicts well only among models trained in similar ways, because it leans on habits those models share. Causal evidence loses less when the training procedure changes.

A second hypothesis would explain why: **an intervention helps to the extent that it pushes the network into internal states that unfamiliar inputs also reach.** An intervention that stays among familiar states should add nothing.

## What is not already known, as far as we found

1. A head-to-head test of causal and observational evidence as predictors *across* independently trained models.
2. Whether either kind survives a change in the training procedure.
3. A measurable condition that says beforehand when an intervention will be informative.

## Closest papers and the difference

| Paper | A reviewer would say | Our difference |
|---|---|---|
| 2507.06445 [P] | "They already predict this from internals" | They score observational evidence only; we compare kinds of evidence under training shift |
| 2505.11770 [P] | "They already show causal is better" | Within-model prediction of single answers, not which model generalises |
| 2611.39166, workshop [P] | "They already describe which states patching reaches" | They ask which mechanisms can be told apart; no link to unfamiliar inputs or prediction |
| 2611.26711, NeurIPS 2026 [P] | "Causal tests can be fooled" | They show false positives; we ask whether passing the test predicts anything |
| 2612.42428, 25 Dec 2026 [P] | "Predictors depend on what you vary" | Sharpness and ordinary test accuracy; no causal against observational comparison, no new kinds of input |

Also relevant: 2610.02098 (faithfulness can prefer the worse circuit) [P]; 2605.05508 (interpretation as evaluation, position) [P]; 2607.13899 (competition to tell robust from brittle reasoning using internals: shows interest, and competition) [P]; 2602.22968 (certified circuits) [A]; 2510.04842 (robust causal abstraction) [P].

## The experiment that could kill it

Li et al. released their 270 Dyck models, data and scoring code (MIT licence). No training is needed.

1. Reproduce 0.85, 0.73 and 0.54.
2. From familiar inputs only, compute causal measures for each model: the effect of ablating each head, and of swapping its activity between inputs.
3. Score each kind of evidence with the same classifier, the same number of features and the same splits: random, and unseen training settings.
4. Compare with strong baselines: hyperparameters, output confidence, and **behaviour on random altered inputs**.

| Result under unseen settings | Decision |
|---|---|
| Causal beats observational by at least 0.05 AUROC, 95% interval above 0 | Continue; confirm on new populations |
| Interval within ±0.05 | Hypothesis 1 is false; stop, unless hypothesis 2 explains when it holds |
| Interval too wide to say | Train a larger population once, then decide |
| Altered-input baseline matches or beats both | **Stop.** Looking inside is not needed |

Only six of the nine settings can be scored, so a wide interval is likely. Results on these models are screening only: they are public and we have seen their published numbers. Any claim needs new populations.

## Possible contributions, if it survives

- **Method:** choose interventions by how well they cover states that unfamiliar inputs might reach, and use them to rank models before deployment.
- **Theory:** (a) two networks can agree on every familiar input, inside and out, and still differ elsewhere, so observation alone cannot decide without assumptions about training. This part is easy. (b) A bound on prediction error in terms of how well the intervened states cover the new ones. This part is hard and is what would count.

## Evaluation for a real paper

At least three tasks with several possible rules; at least three kinds of training shift (optimiser, architecture, data order or mix); hundreds of models each; then families of public language models trained with several seeds. RIFT's program generator can supply one task with exactly known rules. Predictors are fixed before unfamiliar inputs are scored.

## Main risks

1. **"Why not just test the model on odd inputs?"** The strongest objection. It is a baseline in the first experiment for that reason.
2. Toy models only. Seeds of large models are scarce.
3. The two papers may differ simply because they predict different things. That would settle the dispute but be a smaller paper.
4. An active field; this could be published by others at any time.

---

# Dossier B: experiments when every candidate model is wrong

**Question.** How should a learner choose experiments when all its candidate models miss the same mechanism?

**Why stop.** *Learning to Outgrow a Theory* (2610.07627, ICLR 2027 [P]) states this problem in nearly the same words. It proves that a one-step information-seeking policy can always pick the uninformative experiment, gives a class-rejection test that stays valid under adaptive experiments, chooses the model edit and the experiment together, and detects when its library is insufficient in 88% of cases. It tests on 400 controlled systems and several external sets.

| Also close | What it covers |
|---|---|
| ICLR 2027 blog post, *A World Model Is Only as Good as Its Experiments* [A] | The same failure, shown simply |
| R-IDeA, 2506.07805, AISTATS 2026 [A] | Active learning under misspecification |
| 2603.14094 [A]; 2511.07671 [A] | Robust versions of information gain |
| 2608.09696 [A] | Language-model-assisted experiment design for mechanistic models |

**What is left.** Its stated limits: partial observation, expensive or irreversible experiments, large simulators. One could also ask only about missing mechanisms *that matter for the decision*. Both read as extensions of that paper.

| Item | Answer |
|---|---|
| Hypothesis | Ignoring irrelevant model errors saves experiments without hurting decisions |
| Kill test | Their method with a decision-weighted score does equally well |
| Method / theory | Decision-weighted rejection test / sample bound for decision-relevant errors |
| Evaluation | Their environments, with tasks where the missing part does and does not matter |
| Reopen if | We find a failure of their method that a weighted score cannot fix |

---

# Dossier C: prediction error against decision quality

**Question.** When does lower prediction error give worse decisions, and what should be learned instead?

**Why stop.** The claim is known since at least 2020 (objective mismatch) and was crowded in the second half of 2026:

| Paper | What it covers |
|---|---|
| 2609.32322 [P: abstract, introduction] | Decision-relevant prediction error, with sufficient conditions for when it ranks models correctly and total error cannot |
| 2610.05550 [P: abstract] | Which error component matters, across four model families |
| 2610.19375, 2611.28919, 2610.04539, 2607.14169, 2607.01736, 2611.40265 [A] | Weak link between error and planning; selection and alignment fixes |

**What is left.** We found no lower bound for this mismatch under the shift caused by the agent's own policy. That was one search, and older value-aware theory was not checked.

| Item | Answer |
|---|---|
| Hypothesis | No rule that uses only logged prediction error can pick the best model once the policy changes the states visited |
| Kill test | An existing off-policy or value-aware bound already implies it |
| Method / theory | Few-query model selection / the lower bound itself |
| Evaluation | Standard offline control tasks |
| Reopen if | Someone with strong RL theory joins |

The earlier idea "does the model know when to check?" (`PLAN_V3.md`) sits between B and C. It is parked: the pieces are published (WhatIf, CoLaP, RLVB) and only the combination looked open.

---

# Comparison

| | A | B | C |
|---|---|---|---|
| Original | Plausible, unproven | No | No |
| Matters to others | Yes, if it holds beyond toys | Yes | Yes |
| Can be supported | Yes, first test needs no training | Yes | Needs hard theory |
| Closest paper leaves room | Yes | Little | Little |

# Next steps

1. Run the kill experiment for A.
2. In parallel, read in full: 2507.06445, 2505.11770, 2602.16698, 2611.39166, 2611.26711, 2610.02098, and follow their citations.
3. If A fails, return to searching for contradictions. Do not revive B or C by default.
