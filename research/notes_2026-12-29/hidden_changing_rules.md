# Consistent beliefs about hidden or changing rules in long imagined rollouts

Search date: 29 Dec 2026. Reading labels on each paper:
- **[partial]** = PDF/HTML opened; abstract plus the specific method, results or limitation passages cited were read, not every page.
- **[abstract]** = abstract and at most the first page.
- **[snippet]** = search-result summary only. Treat as unverified.

No paper here was read end to end. "I found no paper" means none in about 35 searches, not proof of absence.

**Bottom line for the writer**
1. Idea E's *mechanism* is not new. Variational Temporal Abstraction (VTA, 2019) already has a sampled latent that is copied until a learned boundary fires, then re-sampled, conditioned on the action, and used in imagination. Variational Sparse Gating (2022) already updates only a subset of latent dimensions. FANS-RL (2022) already has factored change factors.
2. Training with a martingale-type loss is not new. Ye and Namkoong (2024) did it on small transformers; Kim et al. (2026) did it on LLMs.
3. What I did not find: a learned model in which an *imagined action* edits part of an *uncertain* rule, scored against the exact posterior and exact regret; or a coherence loss that says which parts of the belief must stay still and which must move under an imagined edit. That is the most defensible opening. It is a question-and-evaluation contribution plus a loss, not a new architecture.
4. One premise in the brief needs correcting. "Commit" should NOT fail just because actions *reveal* a rule. It fails when the rule itself *changes* and the model does not simulate the change (see section 2).

## 1. In-context world models and hidden-context MDPs with changes. Has anyone studied an imagined action that changes the rule?

### Takeaway
Within-episode hidden changes are well covered, and a December 2026 benchmark even has changes triggered by what the agent does. But that work reacts after the change is seen. I found no study that rolls out an action-caused change of an uncertain rule *inside imagination* and checks it against an exact posterior.

### Cited Findings

**Closest competitor**
- *ShiftWM-Bench: Planning with Frozen Latent World Models under Hidden Within-Episode Dynamics Shifts*, arXiv 2612.01237, 1 Dec 2026 [partial]. Four state-triggered changes: actuator scale after accumulated joint motion, friction after sustained contact, action-mapping rotation after a stable grasp, command delay after crossing a door. Timing and parameters are hidden from the planner. — [ShiftWM-Bench](https://arxiv.org/pdf/2612.01237)
  - The belief is inferred from the last five completed blocks of real prediction errors, over a predefined set of response classes. All candidate plans are then ranked under the single most probable class. — [ShiftWM-Bench, sec. 4](https://arxiv.org/pdf/2612.01237)
  - Mean success over four tasks: 47.7% native, 64.8% with better search, 72.7% with belief recovery. The authors say their objective is "not ... a Bayes-optimal objective". Contact friction regresses. — [ShiftWM-Bench](https://arxiv.org/pdf/2612.01237)
  - It lists PETS, PEARL, VariBAD, SeCBAD and DynaMITE-RL as related work, so reviewers will connect these lines. — [ShiftWM-Bench, sec. 6](https://arxiv.org/pdf/2612.01237)

**Latent context that changes within an episode**
- *DynaMITE-RL*, arXiv 2402.15957, Feb 2024, v2 Dec 2024, NeurIPS 2024 [abstract]. Episodes split into sessions with a fixed latent; adds within-session latent consistency, session masking and prior latent conditioning. — [DynaMITE-RL](https://arxiv.org/abs/2402.15957)
- *SeCBAD: An Adaptive Deep RL Method for Non-Stationary Environments with Piecewise Stable Context*, arXiv 2212.12735, NeurIPS 2022 [abstract]. Jointly infers belief over context and over segment length; the belief is added to the policy's state. — [SeCBAD](https://arxiv.org/abs/2212.12735)
- *Reinforcement Learning in Presence of Discrete Markovian Context Evolution*, arXiv 2202.06557, Feb 2022, ICLR 2022 [partial]. Sticky HDP over discrete contexts, forward-backward inference, MPC or SAC. Its taxonomy already names the case where context "evolves according to a Markov process and depends on state and/or action variables". An appendix experiment has state-dependent context. — [Ren et al.](https://arxiv.org/html/2202.06557)
- *Factored Adaptation for Non-Stationary RL (FANS-RL)*, arXiv 2203.16582, NeurIPS 2022 [partial]. Individual latent change factors in a factored MDP, sparsity loss on the graph masks, changes within and across episodes. For discrete within-episode changes it assumes the change times are the same steps in each episode. — [FANS-RL](https://arxiv.org/pdf/2203.16582)
- *In-Context Learning Under Regime Change*, arXiv 2604.16988, Apr 2026 [partial]. Shows transformers exist that average over candidate change points; trained ones match optimal baselines on synthetic linear regression and linear dynamical systems. Limits: theory covers one change point and a linear task. No action-caused change was found in the text searched. — [Dudley et al.](https://arxiv.org/pdf/2604.16988)
- *DALI: Dynamics-Aligned Latent Imagination*, arXiv 2508.20294, Aug 2025 [partial]. "The context is latent and remains fixed within an episode". — [DALI](https://arxiv.org/html/2508.20294)
- *Changepoint-Aware World Models*, arXiv 2609.18950, Jul 2026 [abstract]. DreamerV3 detects abrupt shifts with CUSUM on its own real prediction error, then forgets stale replay. — [CAWM](https://arxiv.org/abs/2609.18950)
- *Considering Context: When World Models Need Context Encoders*, arXiv 2610.06651, Oct 2026 [abstract]. Splits the value of context into a part recoverable from history and a residual, both measured on next-step prediction. — [Smirnov et al.](https://arxiv.org/pdf/2610.06651)

**Agent-caused change (the action does alter the hidden rule)**
- *Off-Policy Evaluation for Action-Dependent Non-Stationary Environments*, arXiv 2301.10330, Jan 2023 [partial]. Names "active non-stationarity": change induced by interacting with the system. It estimates future policy performance across episodes; it is not an imagined-rollout world model. — [2301.10330](https://arxiv.org/pdf/2301.10330)
- *Learning Latent Representations to Influence Multi-Agent Interaction (LILI)*, arXiv 2011.06619, Nov 2020 [abstract]. Learns how the ego agent's behaviour changes the partner's hidden strategy at the next interaction, then exploits it. This is an action changing a hidden rule, between interactions. — [LILI](https://arxiv.org/abs/2011.06619)
- *Baba Is AI*, arXiv 2407.13729, Jul 2024, v2 Sep 2025 [abstract]. The agent edits rules by moving word tiles; three multimodal LLMs "fail dramatically" when rules must be manipulated and combined. The rules are visible, so there is no rule uncertainty. — [Baba Is AI](https://arxiv.org/abs/2407.13729)
- *WorldRuler: Interactive World Modeling under Configurable Rules*, arXiv 2611.24869, Nov 2026 [abstract]. Executable rule graph drives video generation; rules are user-given, not inferred. — [WorldRuler](https://arxiv.org/pdf/2611.24869)

### Inferences
- "Rules change mid-episode" alone will not count as new. "Triggered by the agent's behaviour" alone is now taken by ShiftWM-Bench (four weeks old at the time of writing).
- The distinction still open: ShiftWM-Bench's trigger is outside the model. Its belief is updated from completed real steps and each candidate is scored under one response class. It does not predict "plan A will flip the rule at step 7, plan B will not".
- Formally, a hidden rule changed by actions is just a POMDP whose hidden state includes the rule. A theory reviewer will say so. The claim must be about what *learned sequence models* do, not about a new decision problem.

### Gaps
- DynaMITE-RL's exact generative assumption on action-dependence of session changes was not confirmed from its full text.
- "Context-Adaptive World Models for Visual OOD Generalization" (IJCAI 2026, paper 949) appeared in search with within-episode shifts and several context vectors [snippet]. Worth opening: https://ijcai.org/proceedings/2026/949

## 2. Prior work that kills Idea E (keep a sampled rule; learn when an imagined event should re-sample or edit only part of it)

### Takeaway
The mechanism is largely anticipated. E cannot be sold as a new gated-latent architecture. What survives is narrower: action-caused edits to an uncertain, factored rule, learned from data, checked against exact posterior and regret.

### Cited Findings

**Kills "sample, keep, re-sample when an event fires"**
- *Variational Temporal Abstraction (VTA)*, Kim, Ahn, Bengio, arXiv 1910.00775, Oct 2019, NeurIPS 2019 [partial]. A stochastic high-level latent z follows: copy z(t-1) if the boundary bit is 0 (COPY), otherwise draw a new z (UPDATE). The boundary bit is itself predicted from the state. — [VTA](https://arxiv.org/pdf/1910.00775)
  - The appendix gives an action-conditioned version, p(z_t | a_t, z_<t, m_<t), where the action "is only affecting the UPDATE operation". The model is used for imagination in a planning agent. — [VTA, appendix](https://arxiv.org/pdf/1910.00775)
- *THICK: Learning Hierarchical World Models with Adaptive Temporal Abstractions*, ICLR 2024 [partial]. A sparsely changing context c_t = g(a_{t-1}, c_{t-1}, z_{t-1}) with a sparse gate; the high level predicts "states and actions that lead to a context change". — [THICK](https://proceedings.iclr.cc/paper_files/paper/2024/file/13b45b44e26c353c64cba9529bf4724f-Paper-Conference.pdf)

**Kills "edit only the affected part"**
- *Learning Robust Dynamics through Variational Sparse Gating (VSG)*, arXiv 2210.11698, Oct 2022 [partial]. Per-dimension Bernoulli gates choose which parts of the recurrent state are updated or copied; the gate input includes the action. — [VSG](https://arxiv.org/pdf/2210.11698)
- *FANS-RL* (above): factored change factors with sparse graphs. — [FANS-RL](https://arxiv.org/pdf/2203.16582)
- *Bayesian Reinforcement Learning in Factored POMDPs*, arXiv 1811.05612, Nov 2018 [abstract]. Exact-style factored Bayes-adaptive POMDP, joint posterior over state and model, tree search. Dynamics are unknown and learned. — [FBA-POMDP](https://arxiv.org/abs/1811.05612)

**Kills "a commit-style latent for coherent trajectories" as a JEPA claim**
- *MDN-VJEPA: Multimodal Probabilistic Joint-Embedding World Models*, arXiv 2610.13956, Aug 2026 [partial]. One shared categorical mode controls a whole future block; also a Chapman-Kolmogorov loss that makes direct and composed predictions agree. The paper reports that keeping the full multimodal belief gives substantially better planning decisions than its mean, in controlled experiments. It does *not* model how the mode evolves: "does not introduce a separate dynamics model p(M_t+1 | M_t)". — [MDN-VJEPA](https://arxiv.org/pdf/2610.13956)
- *UWM-JEPA: Predictive World Models That Imagine in Belief Space*, arXiv 2605.25313, May 2026 [abstract]. A density-matrix latent with a unitary predictor, so blind rollout cannot dissipate the represented uncertainty. — [UWM-JEPA](https://arxiv.org/abs/2605.25313)

**Kills "edit rules on evidence" in LLM agents**
- *EvoBelief: Falsifiable World Models for Self-Improving LLM Agents*, arXiv 2610.12789, Oct 2026 [partial]. Rules stored as testable hypotheses; counterexamples "narrow or retire rules". Updates come from later observations and experiments. In MiniGrid, a silent key switch retires the rule. — [EvoBelief](https://arxiv.org/pdf/2610.12789)
- *PileBelief*, arXiv 2609.22858, Sep 2026 [snippet]. Completed interactions update a measured belief; hypothetical actions advance a separate imagined copy. — [PileBelief](https://arxiv.org/html/2609.22858)

**Exact synthetic world where rules sometimes change**
- *RL Can Only Reinforce What It Sees Succeed*, arXiv 2611.26084, Nov 2026 [partial]. Small GPTs (1.3M-85M parameters) trained from scratch on 9 million games by a Bayesian player; exact posterior that the rule changed. The base model tracks it closely (56% vs 57% after two failures). RL then makes choices decisive and less like the ideal belief. Take-off needs roughly 35 groups containing a success. — [2611.26084](https://arxiv.org/pdf/2611.26084)
  - It is a policy study, not a world model or rollout study, but it makes "small model, exact posterior, changing rules" a known format.

**What commit can and cannot do**
- *Efficient Bayes-Adaptive RL using Sample-Based Search (BAMCP)*, arXiv 1205.3109, 2012 [partial]. Lemma 1: sampling one model at the root and keeping it for the whole simulation gives the same distribution over histories as updating the belief at each step, for all policies on the belief MDP. — [BAMCP](https://arxiv.org/pdf/1205.3109)

### Inferences
- From BAMCP Lemma 1: with a *static* rule, commit is exact even if actions reveal it, provided the imagined policy sees only the imagined history and not the sampled rule. If each action sequence is fixed in advance (as in scoring programs), there is no problem at all. If the plan may peek at the sampled rule, value is over-estimated. So drop "commit fails when actions reveal rules" from the motivation.
- If the rule changes by a *known* law, the exact fix is simple: sample the starting rule, then simulate the change. A strong baseline is therefore "commit + rule transition", which is VTA-like. Idea E must beat or equal this, not only plain commit.
- E becomes non-trivial only when at least one of these is hidden: what triggers an edit, which symbol is edited, or what it becomes. Then the sample must include the *edit law* as well as the rule table.
- A clean framing with old roots: *revision* (I learn more about a fixed world) versus *update* (the world changed). Friedman and Halpern treat both formally — [cs/9903016, JAIR 1999, abstract](https://arxiv.org/abs/cs/9903016). I found no neural sequence-model study using this split on imagined rollouts (one targeted search only).

**Verdict on E:** novelty of mechanism: low. Novelty of question and test: moderate. Safe wording: "we ask whether learned rollout models can distinguish imagined evidence from imagined rule change". Unsafe wording: "we introduce a world model with a persistent latent that re-samples at events".

### Gaps
- Not checked: hierarchical options literature, Bayesian program-learning and cognitive-science work on rule-changing games, and post-VTA variants. A reviewer from these areas could know closer work.

## 3. Belief consistency as a training signal

### Takeaway
Yes, people have trained sequence models with martingale or exchangeability losses, in both small transformers and LLMs. All instances I found assume a *fixed* hidden concept and repeated queries. I did not find one for action-conditioned, evolving states or for rules that change, nor a commit sampler distilled into a sequence model for rollouts.

### Cited Findings

**Martingale or exchangeability as a test**
- *Is In-Context Learning in Large Language Models Bayesian? A Martingale Perspective*, Falck, Wang, Holmes, arXiv 2406.00793, Jun 2024 [partial]. The martingale property is necessary for exchangeable, Bayesian behaviour; LLMs violate it. A diagnostic; it does not train. — [Falck et al.](https://arxiv.org/abs/2406.00793)
- *What does a Bayes-filtered transformer believe? A predictive Monte Carlo approach*, arXiv 2607.17060, Jul 2026 [abstract]. Reads the implied prior and posterior from the model's own generated futures. Notes that comparing predictions is fragile because different posteriors can share the same mean prediction. — [Aswadi et al.](https://arxiv.org/pdf/2607.17060)

**Trained with such a loss (kills the simple version)**
- *Exchangeable Sequence Models Quantify Uncertainty Over Latent Concepts*, Ye, Namkoong, arXiv 2408.03307, Aug 2024, v3 Nov 2024 [partial]. Adds a KL penalty between the one-step prediction and the two-step prediction that averages over the model's own next outcome ("CID-Regularizer", 50 Monte Carlo samples, weight 0.1). Tested on regression tasks. In their comparison, changing the causal mask worked best, better than the loss. — [Ye and Namkoong](https://arxiv.org/pdf/2408.03307)
- *From Drift to Coherence: Stabilizing Beliefs in LLMs*, Kim, Lee, Fong, Lee, Lee, arXiv 2606.17832, Jun 2026 [partial]. Self-consistency loss: cross-entropy from an earlier-horizon prediction to a stop-gradient later-horizon prediction from the model's own rollout; LoRA fine-tuning of two 7-8B models. — [Kim et al.](https://arxiv.org/html/2606.17832)
  - Expected calibration error on CSQA fell from 0.107 to 0.067 for the best variant, but gains are not uniform. The authors stress that the martingale property "does not inherently ensure that the model is well-calibrated". — [Kim et al.](https://arxiv.org/html/2606.17832)
- *MDN-VJEPA* (above): direct-versus-composed distributional consistency for latent world models. — [MDN-VJEPA](https://arxiv.org/pdf/2610.13956)

**Martingale posteriors on in-context models (inference, not training)**
- *Uncertainty Quantification for Prior-Data Fitted Networks using Martingale Posteriors*, arXiv 2505.11325, 2025 [snippet]; *TabMGP*, arXiv 2510.25154, 2025 [snippet]. — [2505.11325](https://arxiv.org/html/2505.11325v4), [2510.25154](https://arxiv.org/html/2510.25154v3)

**Error accumulation**
- *Self-Correcting Models for Model-Based RL*, Talvitie, arXiv 1612.06018, 2016 [abstract]. Trains the model on its own sampled states ("hallucinated replay"). The bound says self-correction is more tightly tied to planning performance than one-step error. This is the direct ancestor of any DAgger-style rollout training. — [Talvitie](https://arxiv.org/abs/1612.06018)
- *Autoregressive Learning in Joint KL*, arXiv 2605.12316, May 2026 [abstract]. Under joint KL, approximation error has a horizon-free factor, while estimation error has an Omega(H) lower bound. — [Xu et al.](https://arxiv.org/abs/2605.12316)
- *On-policy self-distillation of autoregressive generators*, e.g. OPSD-V, arXiv 2607.08766, Jul 2026 [snippet], and many 2026 self-forcing papers. On-policy rollout training is now crowded. — [OPSD-V](https://arxiv.org/pdf/2607.08766)

**Distilling Bayesian agents**
- *Learning What to Ask and What to Believe: Distilling a Variational Bayesian Agent into Language Models*, arXiv 2611.01245, Oct 2026 [abstract plus limitations]. Llama-3.1-8B learns the queries and the written belief state of a Bayesian teacher; the skill "does not transfer to an unseen task family". — [Li et al.](https://arxiv.org/pdf/2611.01245)
- *PFN-TS* (Thompson sampling through prior-fitted networks), arXiv 2605.10137, May 2026 [snippet]. — [PFN-TS](https://arxiv.org/pdf/2605.10137)

### Inferences
- An ideal next-step model fed its own samples already gives the correct *joint* distribution, by the chain rule. So the GRU's gap is imperfect learning, amplified by horizon, not a flaw of autoregression. This matches the project's "small errors add up, no drift" finding, and the Omega(H) estimation result.
- A consistency loss alone cannot make beliefs correct: a model that ignores evidence is perfectly consistent. It needs the likelihood loss, or exact-posterior supervision, beside it.
- The published losses compare the *same query* one and two steps ahead. That is wrong when the state moves or the rule changes, because the prediction *should* then change.
- **Possible new loss ("edit-aware coherence")**, stated on the rule belief b, not on the next outcome:
  - No edit in the imagined step: the average of b(t+1) over the model's own sampled outcomes equals b(t).
  - An edit on symbol j: that average equals b(t) pushed through the edit. The marginal belief on the other three symbols stays unchanged on average.
  - Correlations between symbols must be pushed forward too, so check pairs or the joint, not only per-symbol marginals.
  - With a hidden trigger, the identity holds only on the joint belief over rule *and* edit law. Applying it to the rule alone would train the wrong thing.
- Known pieces: martingale loss, Chapman-Kolmogorov loss, sparse gates. New piece, as far as I found: conditioning the identity on an imagined, uncertain rule edit. This is an incremental but honest method claim.
- "Commit distilled into a GRU/transformer without a rule code at test time" was not found as such. But it is close to ordinary autoregressive training on data from a latent-variable model, so expect reviewers to see it as engineering unless it answers *why* the plain model misses.

### Gaps
- No evidence found that a martingale loss improves *decision regret* in multi-step rollouts. This is an open empirical question, and the result may be null. Ye and Namkoong's finding that masks beat the loss is a warning.

## 4. Joint versus marginal prediction and decisions: extension to evolving states?

### Takeaway
The theory line is about bandits and repeated queries. I found no direct extension of joint-versus-marginal decision guarantees to action-conditioned evolving states in learned sequence models. PETS and BAMCP cover the practical and Bayesian side.

### Cited Findings
- **Attribution correction:** arXiv 2405.19466 is by Cai, Namkoong, Russo and Zhang, not Osband and Wen. v1 title: *Posterior Sampling via Autoregressive Generation* (May 2024). v5 title: *Active Exploration via Autoregressive Generation of Missing Data* (13 Jul 2026) [partial]. — [2405.19466](https://arxiv.org/pdf/2405.19466)
  - Result: Bayesian regret is controlled by the sequence model's offline prediction loss, without a latent-variable posterior. The setting is online decision-making with multi-armed bandits as the keyword. The current text says exchangeability is not required. — [2405.19466](https://arxiv.org/pdf/2405.19466)
- *Contextual Thompson Sampling via Generation of Missing Data*, arXiv 2502.07064, Feb 2025, v2 Nov 2025 [abstract]. Extends this to contextual bandits; the regret bound again depends on the generator only through offline prediction loss. — [2502.07064](https://arxiv.org/abs/2502.07064)
- *Epistemic Neural Networks*, Osband, Wen et al., arXiv 2107.08924 [snippet], and *Approximate Thompson Sampling via Epistemic Neural Networks*, arXiv 2302.09205 [snippet]. Better joint prediction goes with better decisions in bandits and RL tasks. — [ENN](https://arxiv.org/pdf/2107.08924), [TS via ENN](https://arxiv.org/pdf/2302.09205)
- *MDN-VJEPA* is the nearest 2026 work linking a trajectory-level mode to planning quality. — [MDN-VJEPA](https://arxiv.org/pdf/2610.13956)
- BAMCP proves equality of history distributions for a static unknown MDP. — [BAMCP](https://arxiv.org/pdf/1205.3109)

### Inferences
- A small theorem is reachable. For a fixed plan with bounded return, the value error is at most return range times total variation between the true and model trajectory laws; Pinsker's inequality then gives a bound by the square root of half the joint KL, which is a sum of per-step KLs along true histories. This is textbook (simulation-lemma style), so use it as support, not as the contribution.
- More interesting is a counterexample family: two models with the same per-step marginals but different joint rollouts, one with zero regret and one with large regret, where the gap appears only when a plan contains an imagined edit. The exact simulator can measure it.

### Gaps
- Absence of an MDP extension rests on two searches. Check papers citing 2405.19466 and 2107.08924 before claiming it.

## 5. LLM agents: side effects, consequence prediction, hidden rules, uncertain tools

### Takeaway
There are many 2026 benchmarks for hidden rules and side effects. They mostly score success, violations or predicted state changes. I found none that gives an exact posterior over hidden rules and scores decisions by exact regret.

### Cited Findings
- *World of Workflows (WoW-bench)*, arXiv 2601.22130, Jan 2026, v2 Feb 2026 [partial]. ServiceNow environment, 4,000+ business rules, 55 active workflows, 234 tasks. Finding: "dynamics blindness", LLMs fail to predict invisible cascading side effects. In one example, assigning an asset silently lowers the user's clearance, which then triggers another workflow and a violation. — [WoW](https://arxiv.org/pdf/2601.22130)
  - This is the best real-world story for the project: an action changes hidden state that later rules depend on.
- *CASSANDRA*, arXiv 2601.18620, Jan 2026 [abstract]. LLM-written code for deterministic effects plus a learned probabilistic part for stochastic effects, for business planning. — [CASSANDRA](https://arxiv.org/abs/2601.18620)
- *WALL-E*, arXiv 2410.07484, Oct 2024 [abstract]. Learns code rules from mismatches between real and predicted trajectories and plans with them. — [WALL-E](https://arxiv.org/abs/2410.07484)
- *BizAgentBench*, arXiv 2610.20424, Oct 2026 [abstract]. 50 tasks, 601 discoverable tools, 789 documents; conflicting or outdated guidance and execution validity checks. — [BizAgentBench](https://arxiv.org/pdf/2610.20424)
- *Continual Orchestration Bench*, arXiv 2612.00604, Dec 2026 [abstract]. 128 requests; service owners change policies and the agent must notice. Memory methods close at most 30% of the gap to maximum reward. The change comes from outside, not from the agent. — [2612.00604](https://arxiv.org/pdf/2612.00604)
- *Unfinished-Bench*, arXiv 2611.17460, Nov 2026 [abstract]. 97 scenarios; persistence raised violations of a document rule from 32.2% to 43.6%; 98.3% of these came after the rule was displayed. So part of the problem is compliance, not uncertainty. — [Unfinished-Bench](https://arxiv.org/pdf/2611.17460)
- *EnterpriseSim*, arXiv 2612.01881, Dec 2026 [abstract]. 83 tasks with timeouts and concurrent workers, scored by database state. — [EnterpriseSim](https://arxiv.org/pdf/2612.01881)
- *When Tool Calls Succeed but Workflows Fail*, arXiv 2609.15397, Sep 2026, v2 Nov 2026 [abstract]. Across 98,291 public MCP tools, the standard annotations give "only coarse call-level hints" about effects. Useful evidence that tool behaviour is genuinely uncertain. — [2609.15397](https://arxiv.org/pdf/2609.15397)
- *When Should Models Change Their Minds?* (BeliefTrack), arXiv 2605.30219, May 2026, v2 Aug 2026 [abstract]. Finite belief space, exact turn-level checks, three failures: Failed Stay, Failed Update, Failed Isolation; RL with belief-state rewards helps. — [BeliefTrack](https://arxiv.org/pdf/2605.30219)
- *BayesBench*, arXiv 2606.30850, Jun 2026 [abstract]. LLM belief updates vs a Bayesian reasoner; better inference "do[es] not reliably carry over to downstream prediction". — [BayesBench](https://arxiv.org/pdf/2606.30850)
- *Belief-State Engine*, arXiv 2609.10036, Sep 2026 [abstract]. External exact Bayesian filter for a given POMDP; the LLM sees only the posterior. — [BSE](https://arxiv.org/html/2609.10036v1)
- *Grounded in Imagination (BeliefAct, DUET-Bench)*, arXiv 2611.37955, Nov 2026 [abstract]. Free-form beliefs with probabilities over locations, hidden sorting rules and changes made by others. — [BeliefAct](https://arxiv.org/pdf/2611.37955)

### Inferences
- "Agents fail to foresee hidden side effects" is already shown. "LLMs do not update beliefs well" is already shown. Do not claim either as a finding.
- Remaining gap: choosing an action when the agent is *unsure which rules hold* and *some actions change the rules*, with a known best answer. BeliefTrack and BayesBench update on observed evidence. WoW has action-triggered effects but no exact posterior.
- A small WoW-shaped symbolic task ("this call disables that check") would link the small-model work to agents without LLM-scale cost.

### Gaps
- Titles seen but not opened: CAREFUL-Bench (2611.02978), AgentFaultBench (2611.20711), "Agents' Last Doubt" (2610.24194), TURF (2612.04571), Thinkingbox (2608.19741), CRM-Agent-Bench (2610.32004). Unverified.

## 6. Which gaps can be tested with small models and exact ground truth in 4-6 weeks?

### Takeaway
Best candidate: "imagined evidence versus imagined rule change". It reuses the current task, keeps exact posterior and regret, and has a sharp go/no-go test. Combine a new test with the edit-aware loss, and compare honestly with VTA-style gates.

### Cited Findings
- There is precedent for small, exact, from-scratch studies as papers in late 2026: small GPTs with exact posteriors — [2611.26084](https://arxiv.org/pdf/2611.26084); transformer agents checked against Bayesian beliefs, accepted at ICLR 2027 — [2612.32546, partial](https://arxiv.org/pdf/2612.32546).
- That ICLR 2027 paper reports that agents keep only the belief detail their task and reward need. — [2612.32546](https://arxiv.org/pdf/2612.32546)

### Inferences
All designs, estimates and predictions below are my proposals, not published results.

**Feasibility of exactness.** Four symbols with 12 operators give 12^4 = 20,736 rule tables. If the hidden edit law is one of L options, the exact joint has 20,736 x L entries: about 2 million at L = 100. Enumeration remains practical. A deterministic edit moves probability mass between tables with no added cost.

**Ranked options**

| Option | Question | Likely novelty | Risk | Fit in 4-6 weeks |
|---|---|---|---|---|
| A. Evidence vs change | Does a learned rollout model confuse "I learned about the rule" with "my action changed the rule"? | Moderate-good (question, exact test) | A plain memory model may already handle it | Yes |
| B. Edit-aware coherence loss | Does the generalised martingale identity cut long-horizon regret? | Moderate (method) | Loss may help coherence but not regret | Yes, on top of A |
| C. Learned sparse edits (Idea E) | Can gates find which part to edit? | Low as architecture | VTA and VSG objections | Only as baseline/component |
| D. Joint vs marginal under edits | When do equal marginals give different decisions? | Moderate (small theory + exact counterexample) | May look textbook | Yes, supports A |
| E. RL for edit-triggering plans | Does reward training learn rare rule-editing actions? | Low-moderate | Take-off threshold already in 2611.26084 | Later |

**Suggested task change for A.** Add an "edit" event: when an imagined program meets a hidden condition (e.g. variable 3 reaches 7, or symbol B is used twice), one symbol's operator changes. Four levels:
1. Static rule (current task).
2. Edit is stated openly (known trigger, target and new operator).
3. Trigger known; target or new operator uncertain.
4. Edit law hidden; must be inferred from the 1-4 examples. Add examples if the law is not identifiable, and report the exact posterior's own regret as the floor.

**Baselines that must be present**
- Memory (GRU), and a transformer of similar size.
- Plain commit.
- Commit plus an oracle rule transition: the ceiling.
- VTA-style whole-code copy/re-sample.
- VSG-style sparse per-symbol gate.
- Memory with the published martingale (CID) loss, to show the edit-aware version matters.
- Memory trained on its own rollouts with exact-posterior targets (DAgger/Talvitie-style). If this closes the gap, no new method is needed, and that should be reported.

**Measures**
- Exact regret by rollout length (4 to 32) and by number of edits.
- *False edit*: belief about untouched symbols moves on average when it should not.
- *Missed edit*: belief does not follow the change.
- Joint distribution distance between model and exact posterior rollouts, not only next-step loss.
- Matched pairs: the same visible outcomes reached once by evidence and once by an edit, so the right belief differs.

**Predictions to fix before running**
- Plain commit equals exact at level 1 and fails at 2-4, in proportion to how often the edited symbol is used later.
- Commit plus learned transition does well at level 2. *If it also matches exact at 3-4, the contribution is the test, not a method.*
- Existing martingale loss hurts at levels 2-4, because it penalises correct changes.

**Stop rule.** In week 1-2, compute exact numbers only: how much regret does the exact planner save over "exact but ignores edits"? If small, the task does not need the idea; change the task before training anything.

**Kill checks before writing novelty claims**
- Read in full: ShiftWM-Bench, VTA, MDN-VJEPA, Ye and Namkoong, 2611.26084.
- Check citations of VTA, 2408.03307 and 2406.00793 for "action", "controlled" and "non-stationary".

### Gaps
- Whether level 4 can be identified from 1-4 examples is unknown; it needs the exact calculation.
- No source supports a specific expected effect size.
- Time estimates are judgement, based on reuse of the present exact simulator.
