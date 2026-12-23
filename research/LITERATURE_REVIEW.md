# Literature review

Searched and read 2026-12-23. Evidence labels:

- **[P]** shown in the paper's published experiments
- **[A]** claimed by the authors; we have not verified it
- **[H]** our hypothesis
- **[S]** speculation that needs a test

No result below has been reproduced by us.

## How deeply each paper was read

| Depth | Papers |
|---|---|
| Most of the main text | SWM, SURE-Act, ACA, AD-WM, PLSemanticsBench, Certo |
| Abstract, introduction and limitations or conclusion | ITF, PreVision, Cycle-of-Science, CLWM, PatchWorld, DWM, WorldAA, Lean trajectories |
| Abstract and introduction only | GPC, Reap, WhatIf, CF-JEPA, WRM, PrEx, verdict audit, cRSSM, Executable Counterfactuals, Low-Error, CURE, Search-or-Scoring, Gray, Spatial Induction Heads, ByteSized32 |
| Abstract only | RAVEL (NeurIPS 2026) |
| **Not read this session** | V-JEPA 2, Dreamer/V3, MuZero, Dyna, MPC, ReAct, LATS, Self-Refine, CRITIC, process reward models, LeanProgress, AlphaProof, formal problem-solving in Lean 4, abstract interpretation, symbolic execution, causal representation learning, selective prediction |

Appendices and code repositories were not audited. Both must be done for the first group before submission.

## Closest work

### 1. SURE-Act: "Agents' Last Doubt", Liu et al., arXiv 2610.24194 (Oct 2026)
| Field | |
|---|---|
| Problem | When a tool-using agent should act, search, ask or commit |
| Representation | Text context, Qwen3-1.7B encoder with LoRA |
| Prediction target | Success, interaction cost, critical-error risk |
| Conditioning | Interaction history, legal actions, candidate action |
| Training | Masked outcome regression plus a same-state pairwise ranking loss with a utility-gap margin |
| Evaluation | ToolSandbox: 1,036 decision points, 3,115 executed outcomes, 82 families |
| Results | Ranking loss adds 0.0309 utility over regression alone **[P]**. Family-clustered intervals for the 4B and 8B end-to-end gains include zero **[P]** |
| Limitations | One rollout per action; critical errors increase in every repaired evaluation with component statistics **[P]** |
| Overlap | **This is Candidate C as the directive writes it**: same-state executed branches, multi-part consequences, ranking loss |
| Opportunity | Environment rules never change |
| Reproduction | Not attempted; code availability not checked |

### 2. Software World Models, Su et al., arXiv 2610.04940 (Oct 2026)
| Field | |
|---|---|
| Problem | Predict which downstream components a code change breaks |
| Representation | Text over a typed dependency graph, optional graph tokens |
| Prediction target | Blast set, outcome class, check feedback, failure channel |
| Conditioning | Observed graph, health, history, candidate change |
| Training | SFT warm-up, then GRPO on executed outcomes; same-state branch sets |
| Evaluation | Synthetic worlds and held-out real libraries; F1, ranking regret, return, paid checks |
| Results | F1 0.431 to 0.571, ranking regret more than halved **[P]** |
| Limitations | A supervised risk scorer has higher in-distribution F1 and plan return; cheap checks of every consumer can beat the learned plan **[P]** |
| Overlap | Structured consequences, counterfactual branching, ranking regret, cost-aware verification |
| Opportunity | Execution semantics are fixed; no supplied rules |
| Reproduction | Not attempted |

### 3. "Can a Cacheable Decision Model Follow Rules?" (Certo), Rajput et al., arXiv 2609.37832 (Sep 2026)
| Field | |
|---|---|
| Problem | Does splitting state and candidate encoding destroy rule sensitivity? |
| Representation | Text, Qwen3-4B; joint, dual and multi-vector scorers |
| Prediction target | The action the policy requires. No consequence is predicted |
| Conditioning | Situation and rule text, candidate action |
| Training | Counterfactual pairs that differ in one **situation** condition, so the right action flips |
| Evaluation | Both-sides-correct on 150 pairs: 98.7% vs 30% **[P]**; no clear transfer to real rules **[P]** |
| Limitations | The authors list a **rule-only** counterfactual test as their highest-value missing control and make no claim that predictions depend on the rule |
| Overlap | Action flips, both-correct metric, held-out rule combinations |
| Opportunity | Rule-only flips, executed multi-step consequences, matched-label training comparison |
| Reproduction | Not attempted |

### 4. PLSemanticsBench: "LLMs Lean on Priors, Not Programming Language Semantics", Thimmaiah et al., ICML 2026
| Field | |
|---|---|
| Problem | Do LLMs follow supplied formal semantics? |
| Representation | Program plus small-step or K semantics as text |
| Prediction target | Final state, applied rules, execution trace |
| Conditioning | Program and rules. **No intervention, candidate set or decision** |
| Training | None; 11 models evaluated |
| Evaluation | Accuracy falls by up to 40–60 points under semantic mutation and complexity **[P]** |
| Limitations | Two global mutations (operator swap, symbol renaming) that keep rule structure |
| Overlap | Rule-conditioned execution, operator redefinition, novel symbols |
| Opportunity | Interventions, decisions, training, compositional rule holdout |
| Reproduction | Public benchmark; usable as an external diagnostic |

PrEx (Marinov et al., arXiv 2609.00579) extends this line to predicting whether a program is valid, and which rule it breaks.

## Same-state comparison in latent world models

| Paper | What it already establishes | Overlap with RIFT | What it leaves open |
|---|---|---|---|
| ACA, Wang et al., 2610.04539 | Lower prediction error can favour worse actions; penalising that improves planning in four environments **[P]** | Prediction–planning gap, neuroscience framing, planner-found hard actions | Discrete, rule-specified dynamics |
| AD-WM, Qiu et al., 2609.30264 | Factual error and whole-bank ranking do not follow closed-loop success; elite regret follows it more closely **[P]** | Selection-aware metrics | Changing dynamics |
| CLWM, Zhou & Zhang, 2609.05834, NeurIPS 2026 workshop | Contrastive counterfactual loss cuts exploitative failures 18.4% to 9.7% **[P]** | Counterfactual separation objective | Lists distribution shift as unsolved |
| DWM, Li et al., 2609.02885 | Matching a prediction to its own action's outcome beats next-state training **[P]** | Discriminative same-state training | Web domain, LLM judges |
| WhatIf, Yang et al., 2611.33745 | Paired futures cancel errors common to both branches **[A]** | Paired interventions, composition | Rules are not an input |
| CF-JEPA, Balestriero et al., 2611.24778 | Factual training cannot answer some counterfactuals; difference correction helps **[A]** | Consequence deltas | Hidden disturbances rather than stated rules |
| Low-Error, Min et al., 2610.05550 | Splits error into shared and action-specific parts; correcting the smaller part can help more **[P]** | **Takes the error-decomposition contribution** | Rule shift |
| RAVEL, Ariq & Ahmad, 2611.01139, NeurIPS 2026 | Shared errors can leave policy ranking intact **[A]** | Same as above | Rule shift |
| Search-or-Scoring, Jia et al., 2611.25347; CURE, Kim et al., 2611.22561 | Separate search failure from scoring failure; certify decisions **[A]** | Planner exploitation, trust | Rule shift |

## Agent world models and decision training

| Paper | Predicts | Relevance |
|---|---|---|
| Internalizing the Future, Zhang et al., EMNLP 2026 | Textual rollout and success estimate inside the policy | Fine-tuning on look-ahead traces alone gives imitation without grounding **[A]**. The authors explicitly do not claim full counterfactual reasoning |
| PreVision, Li et al., 2612.04946 | Official test results and rendered behaviour | Task success +10.4 and +7.7 points **[P]**; fixed semantics |
| World Reward Models, Lee et al., 2610.38439 | Which candidate wins, directly | Proves that predict-then-choose cannot beat the best direct selector on the same inputs **[A]**. **A direct challenge to H3** |
| Cycle-of-Science, Zhang et al., ICML 2026 | Effects of hypothesised interventions | Counterfactual preference optimisation; spends real rollouts |
| PatchWorld, Bai et al., 2605.30880 | Executable symbolic world model | Strong symbolic alternative; planning horizon 3 did not beat 1 **[P]** |
| GPC, Qi et al., 2502.00622 | Futures of robot action proposals | Rank-and-refine with a world model is established. The current arXiv title is "Inference-Time Enhancement of Generative Robot Policies via Predictive World Modeling" |
| WorldAA, Pan et al., 2612.13258 | Evaluation framework | World understanding does not imply reliable execution **[P]** |

## Rule and context generalisation

| Paper | Relevance |
|---|---|
| cRSSM, Prasanna et al., RLC 2024 (2403.10967) | Conditions a Dreamer world model on observed dynamics parameters for zero-shot transfer. **Rule-conditioned world modelling is therefore not new as a category** |
| "Verdict Without the Rule", Sadhu et al., 2610.12313 | Deletes, swaps or negates a rule and checks whether a yes/no verdict changes. No candidate actions, consequences or training |
| "Reasoning or Reciting?", Wu et al., 2307.02477 | LLMs drop on counterfactual task variants |
| Executable Counterfactuals, Vashishtha et al., 2510.01539 | SFT lowers out-of-distribution accuracy while RL raises it **[P]**. A warning for any SFT-only study |
| Gray, 2603.17019; Spatial Induction Heads, 2610.09124 | Small transformers can recover or infer unseen rules in cellular automata **[P]** |
| ByteSized32, Wang et al., 2406.06485 | LLMs as text-game simulators; full state and state-difference targets |

## Formal reasoning

| Paper | Relevance |
|---|---|
| Reap, Wang et al., 2611.02678 | Policy–value tree search inside Lean 4. It trains a prover, not a transition predictor |
| "Representing Lean Proofs as Trajectories", Samoylov & Vosoughi, ACL SRW 2026 | Represents proof steps by the state change they cause; small, short-proof dataset |

Lean stays a possible second domain. Nothing here supports starting with it.
