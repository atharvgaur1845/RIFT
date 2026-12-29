# JEPA and latent world models when the rules are partly unknown

Search done 2026-12-29. Reading labels used below:
- **[partial]**: the HTML full text was opened through a summarising reader that returned at most the first ~100k characters. Appendices and late sections were usually not seen. Numbers were transcribed by that reader, not checked by eye. Re-check any number before it goes in a paper.
- **[abstract]**: only the arXiv abstract page was read.
- **[snippet]**: only a search-result summary was seen. Treat as a lead.
- **[not verified]**: from background knowledge, not opened in this session.

**Bottom line**
1. Idea A as stated (predict the memory embedding after real evidence) is already taken. Self-predictive history representations define this exact target, and UWM-JEPA (May 2026) does it in a JEPA with blind rollouts.
2. Idea A also has a mathematical problem here. For a fixed hidden rule, the average future belief IS the current belief. A squared-error JEPA on a posterior-like target can win by copying its input.
3. Idea A2 (martingale penalty on self-generated continuations) exists as a training loss for exchangeable sequence models (2024) and LLM question answering (2026). No version was found for action-conditioned world models, planning or regret. That gap is real but narrow.
4. JEPA is a poor fit for small, clean, discrete data. Several independent sources point the same way.
5. The best surviving JEPA idea is distributional: sample one far-future belief embedding, keep it for the whole rollout. This is a learned version of "commit", so it must beat commit somewhere to matter.

## 1. Which JEPA world models exist for planning or RL, what did they show, and what failed?

### Takeaway
The area is crowded in 2026, mostly with pixels and continuous control. Known weaknesses are collapse, short planning horizons, averaging over several possible futures, and uncertainty that is rarely tested for calibration.

### Cited Findings

**Base planning models**
- V-JEPA 2-AC, "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning", 2506.09985, 2025-06-11 [abstract]. Action-conditioned latent model post-trained on under 62 hours of robot video; zero-shot pick and place on Franka arms in two labs with image goals. — [arXiv](https://arxiv.org/abs/2506.09985)
- DINO-WM, 2411.04983, 2024-11-07, v2 2025-02-01 [abstract]. Predicts future frozen DINOv2 patch features; zero-shot planning on six environments. The target encoder is pretrained and frozen. — [arXiv](https://arxiv.org/abs/2411.04983)
- PLDM, "Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models", 2502.14819, 2025-02-20, v4 2025-10-29 [snippet]. JEPA dynamics with a VICReg-style anti-collapse loss plus inverse dynamics; 23 datasets; planning wins on new layouts and poor data, model-free RL wins with plenty of good data. — [arXiv](https://arxiv.org/abs/2502.14819)
- LeWorldModel (LeWM), 2603.19312, 2026-03 [partial]. Loss = next-embedding MSE + 0.1 x SIGReg (push embeddings toward an isotropic Gaussian). About 15M parameters, one GPU, a few hours; planning up to 48x faster than DINO-WM. — [arXiv](https://arxiv.org/html/2603.19312v1)
- LeWM failure 1: it loses to PLDM and DINO-WM on Two-Room, the simplest task. The authors suggest that a low-complexity dataset cannot easily fill a high-dimensional Gaussian. This is their hypothesis, not a tested cause. — [arXiv](https://arxiv.org/html/2603.19312v1)
- LeWM failure 2: autoregressive error grows with horizon, so planning uses 5 steps with replanning. — [arXiv](https://arxiv.org/html/2603.19312v1)
- TD-JEPA, 2510.00739, 2025-10-01 [abstract]. TD learning gives policy-conditioned long-term latent prediction; matches or beats baselines on 13 datasets; an idealised version provably avoids collapse with proper initialisation. — [arXiv](https://arxiv.org/abs/2510.00739)
- H-JEPA, "End-to-End Learning of Hierarchical World Models for Visual Planning", 2610.06805, 2026-10 [snippet]. Coarser latent levels for longer horizons. — [arXiv](https://arxiv.org/pdf/2610.06805)

**Probabilistic JEPAs**
- VJEPA / BJEPA, 2601.14354, 2026-01-20, listed as an ICML 2026 poster [partial]. Predictor outputs a distribution over future target embeddings (negative log-likelihood + KL). It already claims that JEPA latents act as predictive state representations and sufficient information states, and that rollouts propagate a belief. The visible experiment is a toy linear "Noisy TV" system. — [arXiv](https://arxiv.org/html/2601.14354), [ICML](https://icml.cc/virtual/2026/poster/61579)
- "Your Probabilistic JEPA Is Secretly a Hidden Markov Model", 2608.13621, 2026-08-13 [abstract]. Encoder = amortised filter, predictor = latent dynamics. Also introduces MCJEPA with a learned discrete transition matrix. Controlled experiments only. — [arXiv](https://arxiv.org/abs/2608.13621)
- MDN-VJEPA, 2610.13956, 2026-10 [partial; results not seen]. Mixture predictor. Its Level II draws ONE mode for the whole future block. Its recursive one-step rollout does not keep the same mode over time. A third level penalises mismatch between direct and composed predictions. — [arXiv](https://arxiv.org/html/2610.13956)

**Rollout and uncertainty problems**
- Semigroup-JEPA, 2609.10464, 2026-09-09 [abstract]. Extends LeWM with gravity given as an input and trains through autoregressive rollouts; up to 2x lower open-loop error than DINO-WM. The authors argue most of the gain comes from better encoder features, not better predictor dynamics. The law is GIVEN, not inferred. — [arXiv](https://arxiv.org/abs/2609.10464)
- "Biased Dreams", 2604.25416, 2026-04-28, RLC 2026 [abstract]. In Dreamer's RSSM, ensemble disagreement does not reliably track compounding error; rollouts are pulled to familiar latent regions where estimated uncertainty falls while true error rises. Not a JEPA. — [arXiv](https://arxiv.org/abs/2604.25416)
- "The Posterior-Prior Epistemic Gap", 2611.14955, 2026-11 [partial]. Obstacle signal falls from AUC 0.851 (with observations) to 0.707 after 15 imagined steps; ensemble disagreement does not flag it (AUC about 0.51). One seed. No martingale or tower-property argument in the paper. — [arXiv](https://arxiv.org/html/2611.14955v1)

### Inferences
- "Make a JEPA probabilistic", "JEPA is a belief filter" and "make JEPA rollouts self-consistent" are all claimed already. None can be the headline.
- MDN-VJEPA Level II is close to "commit" at the level of a future block. It should be cited beside PETS TS-infinity.

### Gaps
- No paper named "BeliefJEPA" was found. Closest are UWM-JEPA and BJEPA. The name should not be cited.
- LeJEPA itself was not opened; it is described here only through LeWM.

## 2. Has JEPA been used with partial observability, hidden context, unknown dynamics, in-context adaptation, or text/symbolic reasoning?

### Takeaway
Yes to every one of these. What was not found: a JEPA that keeps a calibrated posterior over a hidden discrete rule and is scored against exact Bayes and exact regret.

### Cited Findings

**Hidden state and belief**
- UWM-JEPA, "Predictive World Models That Imagine in Belief Space", 2605.25313, 2026-05-25 [partial]. Density-matrix latent with a unitary predictor. — [arXiv](https://arxiv.org/html/2605.25313)
  - Target is the EMA encoding of the full history up to t+k. That is an embedding of what the agent will know after seeing the evidence.
  - Rollouts are blind (no observations after t). Loss is squared error after projection.
  - Claims to be the first JEPA-family world model whose latent is an explicit belief.
  - Failure: long-horizon retention unresolved. At k=10 its blind score is -0.042 +/- 0.086. Calibrated posterior structure is declared out of scope.
  - Useful result: actions only mattered when trained against counterfactual targets. Accuracy 0.770 with correct actions vs 0.639 with wrong ones; the LSTM version stayed at 0.530. This requires simulator access, which a symbolic task has.

**Unknown dynamics and adaptation**
- LeMémoire, 2611.38780, 2026-11 [partial]. The closest JEPA to an in-context "memory" model. — [arXiv](https://arxiv.org/html/2611.38780v1)
  - A set reader turns the agent's past transitions into a 16-number dynamics code; no weight updates at test time.
  - Target is the next STATE embedding, not a future memory.
  - The code is fixed during imagination. Only real transitions are written to memory.
  - Deterministic: no posterior, no ambiguity over which world is true.
  - PushT outside the training range: 50.3% to 72.3%. Another world's memory costs up to 33.5 points.
- JEPA-TTT, 2610.00722, 2026-09-30, v2 2026-12-15, NeurIPS 2026 workshop [abstract]. Updates predictor weights during deployment; +153% planning score and -83% latent error over 500 episodes. — [arXiv](https://arxiv.org/abs/2610.00722)
- AdaJEPA, 2606.32026, 2026-06 [snippet]. One gradient step per transition inside the planning loop. — [arXiv](https://arxiv.org/html/2606.32026v1)

**Discrete, symbolic and text**
- Discrete JEPA, 2506.14373, 2025-06 [partial]. Vector-quantised tokens keep colour prediction at 1.0 accuracy over 200 steps while continuous I-JEPA degrades. Early steps favour the continuous version. Visual synthetic data only; NO likelihood baseline on symbols. — [arXiv](https://arxiv.org/html/2506.14373v1)
- "Knowledge, Rules and Their Embeddings: Two Paths towards Neuro-Symbolic JEPA", 2603.13265, 2026 [snippet]. Rules for JEPA and JEPA for rules, on structured domains such as patient risk. — [arXiv](https://arxiv.org/pdf/2603.13265)
- LLM-JEPA, 2509.14252, 2025-09 [snippet]. Adds a JEPA term beside cross-entropy; reports gains that vary with settings. — [arXiv](https://arxiv.org/pdf/2509.14252)
- "The JEPA Paradox in Language", 2607.23531, 2026-07 [partial]. With squared error, the best prediction is the average of the valid answers, which may match none of them. Text JEPA validation rank collapsed from 4.66 to 1.57; about 50% on IMDB vs about 82% for a masked language model. Main diagnostics use one seed, with five-seed support in an appendix. — [arXiv](https://arxiv.org/html/2607.23531)
- "Representation Without Reward: A JEPA Audit for LLM Fine-Tuning", 2605.15394, 2026-05 [partial]. 22 auxiliary losses on Llama-3.2-1B, text-to-regex. None survives multiple-comparison correction. Example: 50.67% cross-entropy only vs 51.27% with BYOL-style JEPA (p = 0.64). Only 3 seeds and one model. — [arXiv](https://arxiv.org/html/2605.15394)
- ProteinJEPA, 2605.07554, 2026-05 [snippet]. Helps only alongside token cross-entropy; the JEPA-only variant loses residue identity. — [arXiv](https://arxiv.org/html/2605.07554)

### Inferences
- LeMémoire is the natural JEPA baseline. Its deterministic code cannot represent "rule 3 or rule 7". That is a clean, testable weakness in tasks with 1-4 examples.
- An exact-Bayes benchmark of JEPA world models under rule ambiguity looks open. It is an evaluation contribution, not a new method.

### Gaps
- Absence of a paper in these searches is not proof of absence.

## 3. Prior work that kills Idea A (predict the future belief, not the future state)

### Takeaway
Idea A as worded is not new. The target is defined in 2020-2024 POMDP theory and used in a JEPA with blind rollouts in 2026. Only a distributional, commit-once version aimed at a hidden rule may be new, and that novelty is a narrow combination.

### Cited Findings

| Work | What it already covers | Threat |
|---|---|---|
| "Bridging State and History Representations: Understanding Self-Predictive RL", 2401.08898, 2024 [partial] | ZP condition: predict the encoder applied to the NEXT HISTORY from current latent and action. Stop-gradient or EMA target, collapse analysis, POMDP experiments. | **Fatal to the target** |
| UWM-JEPA, 2605.25313 [partial] | JEPA whose target is the EMA-encoded history at t+k, used for blind belief rollouts. | **Fatal to "first belief JEPA"** |
| Approximate Information State, 2010.08843, 2020 [abstract] | A history function that predicts reward and its own next value, with planning loss bounds. | **Fatal to the theory claim** |
| PBL, 2004.14646, ICML 2020 [snippet] | Agent state predicts latent of future observations, and that latent predicts the future agent state. Task identity hidden, in DMLab-30. | High |
| TD-VAE, 1806.03107, 2018 [snippet] | Samples a future state from the belief at a later time and learns a jumpy transition to it. | High for the distributional variant |
| Wasserstein Believer, 2303.03284, 2023 [abstract] | Learns a latent POMDP model and a belief update with guarantees. | Medium |
| Deep Belief Markov Models, 2503.13438 [snippet] | Rolls beliefs forward without observations for planning. | Medium |
| VJEPA, 2601.14354 [partial] | Belief propagation in JEPA latent space. | High |

Sources: [2401.08898](https://arxiv.org/html/2401.08898), [2605.25313](https://arxiv.org/html/2605.25313), [2010.08843](https://arxiv.org/abs/2010.08843), [2004.14646](https://arxiv.org/pdf/2004.14646), [1806.03107](https://arxiv.org/pdf/1806.03107), [2303.03284](https://arxiv.org/abs/2303.03284), [2503.13438](https://arxiv.org/pdf/2503.13438), [2601.14354](https://arxiv.org/html/2601.14354)

- 2401.08898 also shows that the future-belief target alone is trivial: a constant encoder satisfies it. It must be paired with reward prediction or another grounding loss. — [arXiv](https://arxiv.org/html/2401.08898)
- The same paper classes PBL as a self-predictive history method with a detached target. — [arXiv](https://arxiv.org/html/2401.08898)
- On 20 MiniGrid tasks, observation prediction BEAT self-prediction. The authors attribute this to deterministic, clean, medium-sized observations. — [arXiv](https://arxiv.org/html/2401.08898)
- In the parts read, 2401.08898 uses latent prediction as an auxiliary loss only, with no imagined planning. — [arXiv](https://arxiv.org/html/2401.08898)
- An "Adaptive World Models" paper on OpenReview keeps one sampled latent task fixed over the imagination horizon, so learned-latent commit also has prior work [snippet; page blocked]. — [OpenReview](https://openreview.net/pdf/29b7d46eda215371cdd94010d36ef41835076cda.pdf)

### Inferences
- **The copy problem (own derivation, standard probability).** Let b be the posterior over a fixed rule and b' the posterior after one more outcome. Then E[b' | history, action] = b. If the target embedding is linear in the posterior, the best squared-error prediction of b' is b. The predictor learns "copy" and learns nothing about consequences. If the embedding is nonlinear, the mean mostly reflects curvature of the encoder.
- So deterministic Idea A is both known and close to empty for a static hidden rule. In UWM-JEPA and similar work the hidden STATE moves, so the target is not trivial there.
- The information is in the DISTRIBUTION of b'. As the horizon grows and evidence identifies the rule, b' becomes a point on one rule. Sampling a far-future belief once is then the same as sampling a rule from the posterior. This is "commit", reached without naming the rules in advance. With uninformative evidence, b' stays a mixture and one draw is not a full commitment.

**Surviving variant A\* : "hindsight-belief commitment"**
- Teacher: the memory network after reading a long real continuation (or many examples) of the same rule, giving embedding m*.
- Student: from 1-4 examples, predict a DISTRIBUTION over m* (categorical codebook or mixture, trained by likelihood in latent space; not squared error).
- Rollout: draw m* once, hold it fixed, roll the state forward conditioned on it. Average action values over draws.
- Grounding: keep the next-step likelihood loss. Without it the latent can collapse.
- What is different: UWM-JEPA uses squared error on a moving state; LeMémoire has a deterministic code; MDN-VJEPA shares a mode over a block but not a hidden rule over an episode; the existing commit model needs a discrete rule code.
- Honest novelty: low to moderate. A reviewer can call it "a neural process or variBAD with a teacher-encoded latent" [not verified]. It needs a case where commit fails: rules made of parts, continuous parameters, more rules than codes, or a rule family unknown to the designer.

### Gaps
- Not checked: full overlap with neural processes, variBAD, PEARL, and privileged-teacher distillation (RMA). This is the biggest remaining novelty risk for A*.
- PBL and TD-VAE were not re-read in full.

## 4. Prior work for Idea A2 (martingale penalty on beliefs along imagined rollouts)

### Takeaway
The loss exists. It has been used on self-generated continuations in supervised sequence models and LLMs. It was not found for action-conditioned world models, planning or regret. One 2026 paper tests the property in in-context RL but offers no fix.

### Cited Findings
- **Closest prior loss, 2024:** "Exchangeable Sequence Models Quantify Uncertainty Over Latent Concepts", 2408.03307 (v3 read) [partial, including Appendix E]. — [arXiv](https://arxiv.org/html/2408.03307v3)
  - Adds a KL penalty making the one-step prediction equal the two-step prediction averaged over the intermediate outcome (the "c.i.d." condition). It shows such predictions form a martingale.
  - The intermediate outcomes are drawn from the MODEL's own predictions. This is the A2 mechanism.
  - Settings: weight 0.1, 50 Monte Carlo samples. Synthetic data. No decision experiments in the text read.
  - Warning: the authors found changing the attention masks more effective than the regulariser.
- **Closest prior loss, 2026:** "From Drift to Coherence: Stabilizing Beliefs in LLMs", 2606.17832, 2026-06 [partial]. — [arXiv](https://arxiv.org/html/2606.17832)
  - Self-consistency loss: cross-entropy between short-horizon and stop-gradient long-horizon predictions averaged over the model's own sampled answers.
  - Theorem: small loss implies an approximate martingale (residual at most C x sqrt(epsilon)).
  - Multiple-choice questions only; no actions or world models. Accuracy about unchanged; calibration improves in several settings but not always. The authors say the property is only necessary, not sufficient.
- **Diagnostic in RL, 2026:** "Is In-Context Reinforcement Learning A Posterior Sampler?", 2610.28977, 2026-10 [partial]. — [arXiv](https://arxiv.org/html/2610.28977v1)
  - Tests the martingale property on 5,000 self-generated continuations. Violated in nearly all bandit settings.
  - Models that violated it still matched Thompson sampling on Gaussian-bandit regret.
  - No regulariser; the fix is named as future work. Bandits only. **An obvious follow-up that others may already be writing.**
- **Diagnostic, 2024:** "Is In-Context Learning in LLMs Bayesian? A Martingale Perspective", 2406.00793 [snippet]. Origin of the test for in-context learners. — [arXiv](https://arxiv.org/html/2406.00793v1)
- **Different but similar name:** "Backward Coherence and Hidden-State Stability in RNNs: A Quasi-Reverse-Martingale Theory", 2606.08934, 2026-06-08 [abstract and introduction]. Penalises failure to recover h_t from h_(t+1). A REVERSE martingale, on real sequences, for stability. Not A2, but it must be cited. — [arXiv](https://arxiv.org/pdf/2606.08934)
- Four differently worded searches joining "martingale", "tower property" or "coherence" with imagined rollouts, world models and POMDPs returned no match. The nearest result, 2611.14955, has no such argument. — [arXiv](https://arxiv.org/html/2611.14955v1)

### Inferences
- **A2 may target a fault this model does not have.** The project already found no drift, only small step errors that add up. A martingale penalty removes systematic drift of the average belief. It does not make each step more accurate.
- **A2 has trivial solutions.** A belief that never changes is a perfect martingale. So is one that commits at once with the right frequencies. The penalty needs the likelihood loss as an anchor.
- **Low regret does not need it.** 2610.28977 is direct evidence that a violation and good decisions can coexist.
- **What must be a martingale.** The posterior over the rule, or the predicted answer to a FIXED probe question ("what does symbol k do to input x?"). The raw GRU state and the prediction for a changing program state need not be. Outcomes must be drawn from the model's own predictive distribution, and actions must be chosen without extra knowledge of the rule.
- Averages use the model's own distribution. A model can be perfectly coherent and wrong.

**Defensible version of A2: "probe martingale under interventions"**
- During training, imagine k steps under arbitrary actions. Before and after, ask fixed probe questions about each symbol. Penalise KL(stop-gradient mean of later answers, earlier answer).
- New parts: action-conditioned rollouts, non-exchangeable program states, probe-based belief, exact posterior for checking, effect on exact regret.
- Honest novelty: moderate as a controlled study, low as a loss. State openly that the loss is adapted from 2408.03307 and 2606.17832.
- **Do this first, no training needed:** measure the probe-martingale gap of the trained memory model and correlate it with regret across seeds and depths. If the gap is near zero or uncorrelated, drop A2.

### Gaps
- Neither paper's regulariser was seen with a full ablation table.
- Papers posted in late December 2026 may not be indexed.

## 5. When is a latent target better than likelihood, and would JEPA help on small discrete symbolic data?

### Takeaway
Latent targets help when observations carry a lot of irrelevant, high-variance detail. This task has none: 8 clean digits, all relevant. JEPA is a poor fit here, and likelihood is the right default.

### Cited Findings

**For latent targets**
- "Joint-Embedding vs Reconstruction: Provable Benefits of Latent Space Prediction", 2505.12477, NeurIPS 2025 [snippet]. Latent prediction needs a weaker condition when irrelevant features are large. Under LOW noise, reconstruction is preferable. Theory concerns self-supervised learning with augmentations, not RL. — [arXiv](https://arxiv.org/abs/2505.12477)
- VJEPA's toy test gives the same picture: with high-variance distractors, generative linear baselines fail and joint-embedding ones do not. — [arXiv](https://arxiv.org/html/2601.14354)
- TD-JEPA's largest gains are from pixels. — [arXiv](https://arxiv.org/abs/2510.00739)

**Against, for this kind of task**
- "When does Self-Prediction help?", 2406.17718, 2024-06-25 [abstract]. Self-prediction is a good AUXILIARY loss; observation reconstruction can give more useful features when used alone. — [arXiv](https://arxiv.org/abs/2406.17718)
- Observation prediction beat self-prediction on clean deterministic MiniGrid. — [arXiv](https://arxiv.org/html/2401.08898)
- LeWM is weakest on its simplest environment. — [arXiv](https://arxiv.org/html/2603.19312v1)
- Text JEPA averages over distinct valid answers and collapses. — [arXiv](https://arxiv.org/html/2607.23531)
- JEPA terms gave no reliable gain over cross-entropy on symbolic text-to-regex. — [arXiv](https://arxiv.org/html/2605.15394)
- A frozen JEPA probe beat a reconstruction probe in only 47-52% of paired time-series comparisons [snippet, blog]. — [ZAAI](https://zaai.ai/blog/jepa-for-time-series)

### Inferences
- With a small finite outcome space, the exact next-step likelihood is computable and is the correct Bayesian objective. A latent loss discards a perfect training signal for an approximate one.
- Averaging is worst here: the mean of digit 2 and digit 7 is not a possible outcome, and 1-4 examples make ambiguity the normal case.
- Extra costs with no gain: target network, anti-collapse term, embedding size, stop-gradient choice.
- JEPA becomes reasonable if the task changes: many distractor variables, noisy or high-dimensional renderings, or a rule family with no known code. Then "likelihood spends capacity on nuisance detail" is testable. This changes the benchmark to suit the method, and the paper must say so.

**Ranked options**

| Rank | Option | Novelty | Chance it helps on current task | Verdict |
|---|---|---|---|---|
| 1 | A2 gap as a diagnostic, tied to exact regret | Moderate (study) | Not a method; answer is informative either way | Do first |
| 2 | A* hindsight-belief commitment | Low-moderate | Should match commit; can win only where codes fail | Main JEPA bet, only on compositional or unenumerated rules |
| 3 | A2 as a training loss | Moderate in this setting | Doubtful, since no drift was found | Only if option 1 shows a gap |
| 4 | Plain future-belief JEPA (Idea A) | None | Low; copy problem | Use as a negative baseline |
| 5 | Next-state JEPA replacing likelihood | None | Low | Do not pursue |

**Minimum fair test for A\***
- Baselines: exact Bayes, memory with likelihood, commit, deterministic LeMémoire-style code, squared-error Idea A.
- Ablations: likelihood vs squared error on m*; draw once vs redraw each step; teacher horizon of 1, 4, 16 extra examples.
- Metrics: exact regret at 4-32 steps, posterior KL, embedding rank (collapse check).
- Stop rule fixed in advance: if A* does not beat commit on unenumerated or compositional rules, report it as a negative result.

### Gaps
- No paper was found comparing JEPA and exact likelihood on small symbolic dynamics with a known Bayes posterior. Conclusions here come from neighbouring evidence.
- "Low chance" ratings are judgement, not measurement.
