# Reinforcement learning for world models and consequence prediction (to end of December 2026)

**How each paper was read** (last tag on each bullet; dates are arXiv submission or version stamps):
- **[TEXT]** = I read large parts of the extracted paper text myself.
- **[DIGEST]** = the paper's HTML was fetched and questions were answered by an automated page reader. On long papers it saw only the first ~100k characters, so appendices may be missed. Numbers come from that reader and should be checked against the paper before they go into a manuscript.
- **[ABSTRACT]** = abstract page only.
- **[SNIPPET]** = search-result summary only. Not verified. Do not cite without opening it.

**Verdicts in one place**

| Idea | Verdict | Closest prior work | What is left |
|---|---|---|---|
| B: RL with self-consistency to one hidden rule, no oracle | Parts taken; exact combination not found | WorldCycle, SWIRL, GrndCtrl, IC-World, "From Drift to Coherence" | One *persistent, re-inferred rule* as the constraint, plus a guard against ignoring the evidence |
| C: predict action differences under one shared rule, regret-weighted | Mostly taken | CQM (closest), WhatIf, Look Back, CAM-DF | Not strong alone. Coupling through an *uncertain persistent rule* inferred from a few examples |
| D: learn when to simulate, verify or act | Crowded, largely taken | SURE-Act, RLVB, Dual-Frontier, Imagine-then-Plan, CAM-DF, ToolGate | The verify value computed from the model's own *joint* imagined consequences, no simulator posterior |
| C + D joined (my suggestion) | No prior work found; not proof of absence | Joint-prediction theory (Wen et al.), Dual-Frontier, RLVB | See the last section |

## 1. What RL work trains world models or LLMs to predict outcomes, and with what rewards?

### Takeaway
Training a world model with GRPO on "how close is the predicted next state to the true one" is established (NeurIPS 2025) and extended to multi-step rollouts, hidden actions and LLM agents. A plain "GRPO on next-state accuracy" or "GRPO on rollout accuracy" paper would not be new.

### Cited Findings
- **RLVR-World** (May 2025, NeurIPS 2025). GRPO on verifiable prediction metrics. Text game: exact-match plus weighted property accuracy, with more weight on *changed* properties. Web: F1 on item changes. Video: negative L1 + LPIPS, including a 7-frame multi-step version. Reports +30.7% accuracy on text games and +15.1% F1 on web pages. Leaves counterfactual, out-of-distribution actions as future work. [DIGEST] — [arXiv 2505.13934](https://arxiv.org/html/2505.13934v2)
- **RWML, Reinforcement World Model Learning for LLM-based Agents** (Feb 2026). GRPO; reward is 1 if the embedding distance to the true next state is below a threshold, else 0 (ROUGE-L for tool outputs). Qwen3-8B on tau2-bench rises 31.9 to 38.8 from world-model RL alone, and 38.0 to 43.7 on top of policy RL. No explicit lookahead at decision time. [DIGEST] — [arXiv 2602.05842](https://arxiv.org/html/2602.05842)
- **Long-Horizon Textual World Modeling through Structured Reasoning** (5 Oct 2026). Qwen3-4B, SFT then tree-structured GRPO. Reward = final-observation quality + "predictive gain" over a frozen raw-history predictor + average quality of intermediate states; malformed output scores zero. Predicts sparse edits in one non-recursive call. At horizon 10 on CEO-Bench it scores 81.73, against 74.81 for the best raw-history baseline. Closed-loop planning is untested. **Directly relevant to small per-step errors adding up.** [DIGEST] — [arXiv 2610.06637](https://arxiv.org/html/2610.06637)
- **PersistWorld, Persistent Robot World Models** (Mar 2026). RL on the model's *own* autoregressive rollouts: shared self-generated prefix, 16 candidate continuations, reward = LPIPS/SSIM/PSNR against ground truth. Slows long-horizon decay but does not remove it. [DIGEST] — [arXiv 2603.25685](https://arxiv.org/html/2603.25685)
- **SWIRL, Self-Improving World Modelling with Latent Actions** (Feb 2026; listed for NeurIPS 2026). The forward model is rewarded by a frozen inverse model's log-probability of the action given the generated next state. The inverse model is rewarded by the forward model's log-probability of the real next state. Both use GRPO. The latent is per step, not persistent. [DIGEST] — [arXiv 2602.06130](https://arxiv.org/html/2602.06130v2)
- **WiA-LLM, What-If Analysis** (Sep 2025). RL with rule-based verifiable rewards to align forecasts with real game transitions. [SNIPPET] — [arXiv 2509.04791](https://arxiv.org/pdf/2509.04791)
- **Decision Assistants** (22 Dec 2026). RL trains free-form predictions of an action's consequences. Reward is a Brier score of a reader model that answers hidden outcome questions using only the prediction. The authors say they do not know the counterfactuals and do not compare actions. [DIGEST] — [arXiv 2612.37771](https://arxiv.org/html/2612.37771v1)
- **WMLLM** (Sep 2026). The agent must predict the consequence of its candidate before acting; prediction error feeds learning. [SNIPPET] — [arXiv 2609.01608](https://arxiv.org/pdf/2609.01608)
- **PreVision, "Predict the Product, Not the Observation"** (3 Dec 2026). **This is not RL.** It is supervised fine-tuning of Qwen3.6-27B on teacher forecasts kept only when they match the truth; the authors name RL as a next step. Gains of 10.4 and 7.7 points over agent-only SFT. [DIGEST] — [arXiv 2612.04946](https://arxiv.org/html/2612.04946)
- **CoCo, "Overcoming Statistical Bias in Action-Controllable World Models"** (5 Aug 2026). Argues video world models ignore actions because motion is predictable without them. Adds consistency constraints across reference, inverse-action and zero-action rollouts, and mirrored scenes. The abstract describes constraints, not an RL reward. [ABSTRACT] — [arXiv 2608.04653](https://arxiv.org/abs/2608.04653)
- **Awareness-of-consequences evidence.** "Acting Without Knowing" (7 Dec 2026) finds that GPT-5, Gemini 3.1 Pro and Qwen3.6-Plus often succeed while predicting their own action's result poorly (prediction quality about 0.45-0.50 on successful actions). No training is done. [DIGEST] — [arXiv 2612.10187](https://arxiv.org/html/2612.10187)
- **EffectWorld, "Small Agents Should Know What Their Tools Do"** (26 Oct 2026). Qwen3-4B, SFT only, with declared tool effects (read, write, destructive) and a replay verifier. In-distribution success goes 53% to 99%; held-out 52% to 81%. Negative-example objectives did not beat SFT. A required baseline or citation for any "side effects of tools" claim. [DIGEST] — [arXiv 2610.35981](https://arxiv.org/html/2610.35981)

### Inferences
- "LLMs are poorly aware of consequences" is now a published finding. The project's 19-of-31 database result supports it but is not a headline contribution.
- RL here mostly replaces likelihood with a task metric. On the symbolic task, next-state supervision is exact and differentiable. A reviewer will ask why RL is needed at all, so multi-step training on own rollouts *without* RL is a mandatory baseline.

### Gaps
- I found no RL paper whose world model must infer a *persistent symbolic rule* from 1-4 examples and is then scored on exact decision regret.

## 2. Decision-aware and value-equivalent world models: what is done, and is an uncertain rule covered?

### Takeaway
"Train the model on what matters for the decision, not on likelihood" dates from 2017 and is standard. Regret-weighted versions exist too. The less-covered part is the hidden, few-shot, persistent rule.

### Cited Findings
- **VAML** (Farahmand et al., AISTATS 2017). Argues log-loss "is an overkill" and builds the value function's structure into the model loss. [ABSTRACT] — [PMLR 54](https://proceedings.mlr.press/v54/farahmand17a.html)
- **Value equivalence / MuZero.** Search summaries report that a simplified MuZero loss upper-bounds the proper value-equivalence loss, and that MuZero-style models generalise poorly to policies unlike the training policy. [SNIPPET] — [What model does MuZero learn?, 2306.00840](https://arxiv.org/pdf/2306.00840)
- **Calibrated Value-Aware Model Learning** (May 2025). Value-aware losses, including MuZero's, are uncalibrated surrogates as normally used and may not recover the right model or value. Calibrated *stochastic* models remain advantageous. [ABSTRACT] — [arXiv 2505.22772](https://arxiv.org/abs/2505.22772)
- **PROWL** (May 2026). An RL adversary finds trajectories with high "regret" and a priority buffer trains on them. The "regret" is **prediction error in latent space, not decision regret**. A loosely constrained adversary exploits camera-thrashing. [DIGEST] — [arXiv 2605.18803](https://arxiv.org/html/2605.18803)
- **AD-WM** (Sep 2026). JEPA world model with action-recovery losses on *predicted* transitions. Regret among the planner's elite candidates tracks success better than factual error does. Hard-start success rises 3.7% to 52.0%. Regret is a diagnostic, not a training weight. [TEXT, partial] — [arXiv 2609.30264](https://arxiv.org/abs/2609.30264)
- **CAM-DF, "Scores Are Not Decisions"** (29 Jul 2026). Classifies the sign of a payoff gap, weighting each example by the gap's size, and proves the minimiser matches the sign of the expected gap. Supervised logistic regression, not a world model. [DIGEST] — [arXiv 2607.27083](https://arxiv.org/html/2607.27083)
- Decision-focused learning is a mature field with regret losses. [SNIPPET] — [survey, 2307.13565](https://arxiv.org/pdf/2307.13565)

### Inferences
- None of these handles choosing between actions when the *rule* is a persistent unknown inferred from a few examples. That gap is an application of known ideas, so on its own it is incremental.
- Warning for any regret weight: ties and near-ties get zero weight, so the model can be arbitrarily wrong there. This matters if the same model must also decide when to verify.

### Gaps
- Grimm et al.'s value-equivalence papers and the MuZero paper were not opened.

## 3. Idea B: RL on whole imagined rollouts, rewarded for self-consistency with one hidden rule

### Takeaway
I did not find the exact combination, but every ingredient is published: oracle-free self-consistency rewards for world models, inverse-model rewards, RL on own rollouts, and coherence losses on own rollouts. The naive version also has an obvious trivial optimum. It is defensible only with an anti-collapse design and a narrow claim.

### Cited Findings
- **WorldCycle** (Aug 2026). The strongest partial kill. "Self-verifiable" RL for long-horizon video world models with **no ground-truth video**: a forward-then-reverse action cycle must return to the start, and repeated cycles must agree. Needs actions with known inverses, so it fails for irreversible processes. No hidden rule is inferred. [DIGEST] — [arXiv 2608.04964](https://arxiv.org/html/2608.04964)
- **SWIRL** (see section 1). "Re-infer the cause from the generated outcome and reward agreement" is already done with GRPO, for *per-step* actions. [DIGEST] — [arXiv 2602.06130](https://arxiv.org/html/2602.06130v2)
- **GrndCtrl** (v2 Feb 2026). GRPO where a frozen 3D evaluator re-infers camera motion from the whole generated rollout and compares it with the commanded action. No human labels. [DIGEST] — [arXiv 2512.01952](https://arxiv.org/html/2512.01952v2)
- **IC-World** (Dec 2025). GRPO that rewards two videos of the same scene for agreeing with each other in geometry and motion. [DIGEST] — [arXiv 2512.02793](https://arxiv.org/html/2512.02793)
- **From Drift to Coherence: Stabilizing Beliefs in LLMs** (Jun 2026). The strongest partial kill on the statistics side. Trains an LLM on its **own predictive-resampling rollouts** so that later predictions agree with earlier ones (a martingale, i.e. no expected belief change without new evidence). Mostly supervised, with an occasional score-function term. Multiple-choice QA only: no world model, no actions. States that this consistency is necessary but not sufficient for calibration. [DIGEST] — [arXiv 2606.17832](https://arxiv.org/html/2606.17832)
- **What does a Bayes-filtered transformer believe?** (Jul 2026). Rolls out a sequence model, then reads one draw of the latent task from each completed rollout. That is exactly the "re-infer the rule from the imagined trajectory" measurement, used for evaluation only, with no training fix. [DIGEST] — [arXiv 2607.17060](https://arxiv.org/html/2607.17060v1)
- **Is In-Context Learning Bayesian? A Martingale Perspective** (2024). Reports that LLMs violate the martingale property. [SNIPPET] — [arXiv 2406.00793](https://arxiv.org/html/2406.00793v1)
- **Incoherence in Goal-Conditioned Autoregressive Models** (v2 Apr 2026). Repeated fine-tuning on own actions removes incoherence in the limit. It concerns policies, not hidden rules. [DIGEST] — [arXiv 2510.06545](https://arxiv.org/html/2510.06545)
- **NeSyS, Neuro-Symbolic Synergy for Interactive World Modeling** (Feb 2026). Induced Python rules rescale a neural world model's probabilities. No RL, no rule-consistency reward, single-step evaluation. [DIGEST] — [arXiv 2602.10480](https://arxiv.org/html/2602.10480v2)
- **DynaMITE-RL** (2024). Meta-RL with a session-level consistency objective on the latent-context posterior. The search summary indicates no imagined rollouts. [SNIPPET] — [arXiv 2402.15957](https://arxiv.org/pdf/2402.15957)

### Inferences
- **What could still be claimed:** "an RL reward that makes a sequence world model behave as if it had sampled one *persistent* rule, by re-inferring that rule from its own rollout." Cite the works above and say "to our knowledge".
- **The trivial optimum.** A model that always uses one fixed rule and ignores the examples gets a perfect score. Consistency is necessary, not sufficient. Minimum guards:
  1. The re-inferred rule must also explain the *given* examples.
  2. Across many rollouts, the spread of re-inferred rules must match the model's first-step belief. Otherwise it collapses to one favourite rule and loses its uncertainty.
  3. Keep the likelihood loss as an anchor, not only a KL penalty.
- **Is it really oracle-free?** In the symbolic task the checker knows all 12 operators and the mod-10 state. That is no *answer* oracle but it is a *hypothesis-class* oracle, and must be stated. A learned inverse model removes this but can be gamed.
- **A theoretical ceiling.** An exact Bayesian next-step predictor, rolled out by sampling, already gives trajectories distributed as "sample one rule and keep it". So B cannot beat the exact-reasoning result that "commit" already matches. Its only possible win is repairing a memory-style model *without* a discrete code.
- **RL may be unnecessary.** Training on own rollouts, or distilling from the commit model, is simpler. If those match, B has no RL contribution.

### Gaps
- Searches cannot prove absence. Vocabulary such as "task inference", "system identification" and "latent context" was only partly covered.

## 4. Idea C: predict the outcome difference between two actions under one shared rule, weighted by regret

### Takeaway
Largely taken. CQM already trains on paired rollouts with common random numbers to predict only action differences, with regret guarantees. WhatIf already writes down one sampled hidden situation shared across all candidate actions. What remains is narrow.

### Cited Findings
- **Counterfactual Quotient Models (CQM), "Learning What Actions Change, Not What the World Does"** (22 Aug 2026). **The main kill.** [TEXT] — [arXiv 2608.22092](https://arxiv.org/pdf/2608.22092)
  - From one state it rolls out every candidate first action with the *same* noise and continuation actions, then trains on centred outcomes. It proves this is the same as fitting all pairwise differences.
  - It proves common noise cancels exactly and gives decision-regret bounds. It says a simulator *or a learned generative model* can supply the pairs.
  - Normalised regret against an absolute world model: Cartpole ~0 vs 0.19; Reacher 0.0011 vs 0.156; Cheetah 0.054 vs 0.204; Walker 0.243 vs 0.254 (the authors call Walker a negative or stress-test result).
  - Not in the text I read: a hidden persistent rule, belief from examples, regret-*weighted* loss, RL, sequence models or LLMs. Models are small MLPs with 12-step branches; only the first action differs.
- **WhatIf: Counterfactual World Models over Action-Grounded Causal Graphs** (25 Nov 2026). Infers hidden physics from history, *samples* it, and passes the same draw through every candidate action. Has a paired-rollout loss and defines hindsight regret. Regret is not in the training loss, though advantages from coupled rollouts weight the action proposal. **Reports no experimental results.** [DIGEST] — [arXiv 2611.33745](https://arxiv.org/html/2611.33745)
- **Look Back: RL with Counterfactual World Models** (22 Nov 2026). Learns to edit an observed trajectory for a different action under the same randomness. Trained by likelihood on shared-noise pairs, or by inverting a diffusion model. Uses counterfactual returns as policy-gradient baselines, with proofs on bias and variance. Lists GRPO-style methods as future work. The randomness is environmental noise, not an uncertain rule. [TEXT, main parts] — [arXiv 2611.29259](https://arxiv.org/pdf/2611.29259)
- **Counterfactual World Models: JEPAs That Reason About "What If"** (18 Nov 2026, Balestriero and LeCun). Reuses the residual of an observed transition for another action; no counterfactual data or retraining. Needs additive disturbance. It **fails when the disturbance scales the command**, which resembles a hidden operator. [DIGEST] — [arXiv 2611.24778](https://arxiv.org/html/2611.24778)
- **CLWM, Learning Counterfactual World Models under Partial Observability** (v2 Oct 2026). Contrastive counterfactual objective from one belief state. No sampled hypotheses, no decision regret. [DIGEST] — [arXiv 2609.05834](https://arxiv.org/html/2609.05834)
- **Regret-gap weighting itself is prior work:** see CAM-DF in section 2. SURE-Act (section 5) also ranks actions by utility gaps from cloned environment states.
- Common random numbers for comparing actions are classical; Look Back credits Glasserman and Yao (1992). [TEXT] — [arXiv 2611.29259](https://arxiv.org/pdf/2611.29259)

### Inferences
- **Coupling does not change the best action in expectation.** The average difference under a shared rule equals the difference of the averages. Coupling only cuts sampling noise, and with cheap imagined rollouts that can be bought with more samples. C as stated is a variance-reduction trick, which CQM already owns.
- **Coupling *is* essential for one quantity: the value of checking before acting.** Example: two rules equally likely, and action a pays 1 under rule 1, else 0.
  - If action b pays exactly as a does, checking is worth 0.
  - If b pays exactly when a does not, checking is worth 0.5 (from 0.5 to 1.0).
  - The per-action predictions are identical in both cases. Independent imagined rollouts give 0.25 for both, which is wrong both times.
- That is the reason to join C to D, and it is where "commit" and "memory" models should differ even with equal per-action accuracy.

### Gaps
- I read CQM's method, experiments and theorem statements but not every proof. Check its conclusion for future work on latent context before claiming a gap.

## 5. Idea D: an RL policy that decides when to simulate, verify or act

### Takeaway
Crowded. Learned lookahead depth with RL, act/verify/clarify routing, supervised counterfactual controllers, exact-posterior RL for stopping, and certified action-gap gates all exist. "We learn when to verify" is not a new claim by itself.

### Cited Findings
- **RLVB, "Lazy Agents Answer Too Early"** (v3, 24 Dec 2026). **The most dangerous for this project.** RL in which the simulator's *exact posterior* scores each turn, and a lookahead on that posterior values "gather evidence" against "answer now". The three smaller models gain 17.1 points over base on average; outcome-only GRPO lowers accuracy on average. No learned world model. Its stated limit: it **needs known rules** so the posterior can be computed, and otherwise the posterior must be estimated. Tasks include hidden-function code puzzles (CodeARC). [DIGEST] — [arXiv 2611.32884](https://arxiv.org/html/2611.32884)
- **SURE-Act, "Agents' Last Doubt"** (Oct 2026). Chooses among ask, search, reversible act and irreversible commit. Trained on 1,036 decision points where every legal action was forced from a cloned state. Supervised with a utility-gap ranking loss. No world model, no disagreement measure. The offline advantage over the best fixed action is zero on unseen families, and critical errors rose end to end. [DIGEST] — [arXiv 2610.24194](https://arxiv.org/html/2610.24194)
- **Dual-Frontier, "When Can an Agent Trust Its World Model?"** (24 Sep 2026). Acts only if the predicted *advantage difference* exceeds a certified bound on decision-relevant model error; otherwise verifies the model or defers. Uses Qwen3-8B among others. Calibrated rule; no RL training was seen. Warns that disagreement or entropy is not an error certificate. [DIGEST] — [arXiv 2609.26293](https://arxiv.org/html/2609.26293)
- **Imagine-then-Plan** (Jan 2026). A learned head picks the imagination length (zero = act directly), refined with RL using reward minus a per-step imagination cost. Qwen3-8B. No real-tool verification, no disagreement signal. [DIGEST] — [arXiv 2601.08955](https://arxiv.org/html/2601.08955)
- **RISE** (Aug 2026). Learned roll/stop scheduler based on expected planning gain minus cost. Supervised, driving only. [DIGEST] — [arXiv 2608.20430](https://arxiv.org/html/2608.20430)
- **Prour, "Clarify the User or Verify the World?"** (26 Sep 2026). Samples interpretations; disagreement between them triggers clarify, residual entropy triggers verify. Fixed thresholds; RL trains only the question writer. The disagreement is about *actions*, not consequences. [DIGEST] — [arXiv 2609.32255](https://arxiv.org/html/2609.32255v1)
- **TRUST** (Jun 2026). Uncertainty-shaped RL reward for direct/tool/ask/unable. Not about consequences. [DIGEST] — [arXiv 2606.06976](https://arxiv.org/html/2606.06976)
- **BlackSwan** (2 Nov 2026). Before each write: predict the effect, list how that could be wrong, test with read-only probes. No RL. [DIGEST] — [arXiv 2611.02950](https://arxiv.org/html/2611.02950)
- **JevAct, "Think Before You Act: Decision Gate"** (28 Oct 2026). Checks before writes; no RL, no predicted consequences. [DIGEST] — [arXiv 2610.38620](https://arxiv.org/html/2610.38620)
- **Certified advice gating** (Sep 2026). Queries an LLM adviser only when a calibrated lower bound on the advice's value covers its price. More than 97% fewer calls, but no proven advantage over simply asking early. [DIGEST] — [arXiv 2609.29548](https://arxiv.org/html/2609.29548)
- **ToolGate** (Jun 2026) treats each tool call as a value-of-information decision with a trajectory-level proxy. **REVOIR** (Sep 2026) uses value of information for clarification. [SNIPPET] — [2606.03054](https://arxiv.org/pdf/2606.03054), [2609.37588](https://arxiv.org/pdf/2609.37588)
- **Current Agents Fail to Leverage World Model as Tool for Foresight** (Jan 2026). Some agents call simulation under 1% of the time and misuse about 15% of rollouts. It *recommends* RL for when to simulate, so the direction is publicly suggested. [DIGEST] — [arXiv 2601.03905](https://arxiv.org/html/2601.03905)
- **Predictive Safety Guardrails Do Not Always Make LLM Agents Safer** (2 Nov 2026). Better or stronger predictions do not reliably improve safety; gains persisted even with corrupted predictions. [DIGEST] — [arXiv 2611.02815](https://arxiv.org/html/2611.02815)
- **Towards a Belief-Based World Model for LLM Agents** (v2 Sep 2026). Hand-built beliefs exposed to a frozen LLM; no RL, no computed value of information. [DIGEST] — [arXiv 2609.00455](https://arxiv.org/html/2609.00455)

### Inferences
- The remaining gap: a verify decision whose value comes from the model's **own jointly imagined consequences of all candidate actions**, learned **without** the simulator posterior RLVB needs. The project's exact posterior would then be used *only for evaluation*.
- Any such paper needs a placebo control (shuffled or corrupted predictions), because 2611.02815 shows a gate can help with useless predictions.

### Gaps
- Two targeted searches for "value of perfect information from a learned world model's coupled rollouts" found only textbook decision analysis. That is weak evidence of novelty.

## 6. Bayes-adaptive and meta-RL: what is claimed about planning with imagined beliefs?

### Takeaway
Sampling one model per rollout and planning over beliefs is long established. "Commit" belongs to this family, and so does "plan with an approximate belief".

### Cited Findings
- **BAMCP** (Guez, Silver, Dayan; May 2012). Monte-Carlo tree search for Bayes-optimal behaviour by lazily sampling models from current beliefs, avoiding belief updates inside the tree. [ABSTRACT] — [arXiv 1205.3109](https://arxiv.org/abs/1205.3109)
- **RL2** (Nov 2016). A recurrent network trained by slow RL implements a fast learner in its activations. Near human-designed algorithms on small bandits and finite MDPs. [ABSTRACT] — [arXiv 1611.02779](https://arxiv.org/abs/1611.02779)
- **VariBAD** (Oct 2019, ICLR 2020). Meta-learns approximate inference over the unknown task and conditions the policy on that uncertainty. [ABSTRACT] — [arXiv 1910.08348](https://arxiv.org/abs/1910.08348)
- **VariBASeD** (21 Feb 2026). Combines variational beliefs, sequential Monte-Carlo planning and meta-RL. [ABSTRACT] — [arXiv 2602.18857](https://arxiv.org/abs/2602.18857)
- **BA-MCTS** (ICLR 2026). Belief over a learned model ensemble, updated during planning, for offline RL. [SNIPPET] — [arXiv 2410.11234](https://arxiv.org/html/2410.11234v4)
- **Toward Efficient Exploration by LLM Agents** (ICLR 2026). An LLM carries out posterior sampling in words: update belief, sample one hypothesis, plan optimally for it. "Commit" in LLM form is therefore published. [SNIPPET] — [arXiv 2504.20997](https://arxiv.org/pdf/2504.20997)
- **MAMBA** (2024) and **MetaDreamer** (2023): meta-RL with imagined rollouts from world models. [SNIPPET] — [2403.09859](https://arxiv.org/pdf/2403.09859), [2311.06673](https://arxiv.org/html/2311.06673)
- **From Predictions to Decisions: The Importance of Joint Predictive Distributions** (Wen, Osband et al.; Jul 2021). Accurate per-input predictions are not enough for many decisions; *joint* predictions are needed. The theory base for the section 4 argument, and it must be credited. [ABSTRACT] — [arXiv 2107.09224](https://arxiv.org/abs/2107.09224)
- **PFN-TS** (May 2026). Thompson sampling with prior-fitted networks, including a joint variant across arms. [SNIPPET] — [arXiv 2605.10137](https://arxiv.org/pdf/2605.10137)

### Inferences
- A memory model can produce coupled outcomes without a code: imagine action a, put that imagined trajectory back in context, then imagine action b. For an exact Bayesian predictor this yields a correct joint draw. For a real one, errors may carry over. One search found no paper testing this for action consequences. It is a cheap experiment and a strong baseline.

### Gaps
- I found no paper with a transformer or LLM as the belief model inside Bayes-adaptive tree search over imagined rollouts (one search only).

## 7. Documented failure modes

### Takeaway
Collapse is the normal outcome of unanchored prediction or consistency rewards. Two mechanisms are well described: rewarding agreement selects trivial answers, and GRPO's normalisation blows up tiny differences.

### Cited Findings
- **Agreement reward collapses.** "Can Large Reasoning Models Self-Train?" (v2, Oct 2025) rewards agreement with the majority answer. It works at first; then all four base models tested suddenly collapse to one template answer (such as "1") for every prompt, with reward and KL spiking together. Changing the KL coefficient did not prevent it; a lower learning rate only delayed it. **The key warning for idea B.** [DIGEST] — [arXiv 2505.21444](https://arxiv.org/html/2505.21444)
- **"The Dark Room in the Reward Channel"** (23 Jul 2026). A dense next-observation prediction reward under GRPO drove Qwen3 agents to near-perfect prediction and 0% task success: they learned to stay where the world is predictable. Cause: dividing by the within-group standard deviation when all rollouts fail, which makes the reward weight irrelevant. Mean-only normalisation fixed it (51.6% vs 0%). Prediction as an auxiliary *loss* did better (69.3%), but a shuffled-target placebo reached 76.0%. Single seed. [DIGEST] — [arXiv 2607.21273](https://arxiv.org/html/2607.21273v1)
- **GrndCtrl:** visual noise builds until the evaluator breaks; rewards sometimes rise while the output is noise. Group normalisation amplifies tiny differences when all rollouts are similar. [DIGEST] — [arXiv 2512.01952](https://arxiv.org/html/2512.01952v2)
- **RWML:** LLM-judge rewards were sometimes hacked; without down-weighting easy samples, training collapsed. [DIGEST] — [arXiv 2602.05842](https://arxiv.org/html/2602.05842)
- **WorldCycle:** random cycle lengths stop the model learning when the reversal comes. A frozen video would also close every cycle, and the page reader saw no direct analysis of this. [DIGEST] — [arXiv 2608.04964](https://arxiv.org/html/2608.04964)
- **2610.06637:** GRPO without a distillation warm start fell to 28.98 at horizon 10, against 81.73 for the full method. [DIGEST] — [arXiv 2610.06637](https://arxiv.org/html/2610.06637)
- **RLVR-World:** gains flatten after hundreds of steps, and the base model overtakes at around 100 samples, a hint of lost diversity (my reading). [DIGEST] — [arXiv 2505.13934](https://arxiv.org/html/2505.13934v2)
- **Accuracy reward and overconfidence:** a plain 0/1 reward is not a proper scoring rule and is expected to make models overconfident. [SNIPPET] — [arXiv 2609.38850](https://arxiv.org/html/2609.38850v1)

### Inferences
- Any RL here should: use mean-only group normalisation, keep a likelihood anchor, log the entropy of the inferred-rule distribution, keep actions fixed or sampled while training the world model (so it cannot seek predictable states), and include a shuffled-reward placebo.

### Gaps
- No paper found measures collapse of *posterior diversity over a hidden rule* under RL. The project's exact posterior could measure this precisely, which would be a small, honest contribution.

## 8. Which RL-based idea could honestly be new here?

### Takeaway
My recommendation (a judgement, not a sourced fact): do not lead with B, C or D alone. The strongest candidate is C and D joined: **train a world model so its imagined outcomes for all actions share one sampled rule, because that joint picture is what tells you whether checking is worth the cost.** RL is used for the act/verify choice, not for next-state accuracy.

### Cited Findings
- Joint predictions, not per-input ones, are needed for many decisions — [Wen et al., 2107.09224](https://arxiv.org/abs/2107.09224) [ABSTRACT]
- Act/verify gates using an action gap exist, with certified error bounds rather than joint hypotheses — [Dual-Frontier, 2609.26293](https://arxiv.org/html/2609.26293) [DIGEST]
- RL with an exact posterior for stopping exists and needs known rules — [RLVB, 2611.32884](https://arxiv.org/html/2611.32884) [DIGEST]
- Coupled difference learning exists, without a hidden rule or a verify option — [CQM, 2608.22092](https://arxiv.org/pdf/2608.22092) [TEXT]

### Inferences
**The candidate method**
1. From the examples, draw K rules (or K coherent rollouts). For each draw, imagine *every* candidate action under that same draw.
2. This gives a K-by-actions table of outcomes. Value of checking = (average over draws of the best action's outcome) minus (best action's average outcome).
3. An RL policy chooses act or verify. Reward = realised outcome minus checking cost. The verify tool returns the true effect of one action or one step, not the whole rule; that partial check is harder and more realistic.
4. The exact posterior and exact regret are used only for evaluation.

**What the claim would be:** "World models with equal per-action accuracy can differ sharply in knowing when to check, because that depends on joint coherence across actions. Training for that coherence fixes it." It is sharper than "we use RL".

**Cheap tests that could kill it early**
1. Compare memory and commit models with per-action accuracy matched. If their value-of-checking estimates are equally good, the idea is dead. Do this first; it needs no RL.
2. Feed memory's own imagined trajectory for action a back into context before imagining b. If this fixes the coupling, no new training is needed, and that is itself a neat finding.
3. If a threshold on the computed value of checking equals the RL policy, drop RL. With a good table the act/verify rule is closed-form, so RL earns its place only when the table is biased or checks are sequential and partial.
4. Include commit + closed-form rule, a RLVB-style exact-posterior teacher (upper bound), an entropy-threshold gate, and a shuffled-prediction placebo.

**Main risks**
- Commit already gives coherent joint draws. If commit plus the closed-form rule is optimal, the method reduces to "posterior sampling plus textbook value of information". The contribution must then be the *diagnosis* (per-action accuracy hides the failure) and the LLM setting, where no discrete code exists.
- For Qwen3-8B, the analogue is to sample several hypotheses about a database's hidden rules (triggers, cascades), imagine all candidate actions under each, and check with a read-only query when the table says so. BlackSwan, EffectWorld, SURE-Act and Dual-Frontier are the baselines reviewers will expect.

**Ranking (my confidence that novelty would survive review):** C + D joined: moderate. B with the anti-collapse guards: low to moderate, and technically riskier. D alone: low. C alone: low. GRPO on next-state accuracy: none.

### Gaps
- Novelty was judged from roughly 25 searches, not a systematic review. Before writing, re-search "joint predictive", "value of information" + "world model" and "coherent counterfactual", and follow citations of CQM, RLVB and Dual-Frontier.
- Nothing here was tested. No models were run.
