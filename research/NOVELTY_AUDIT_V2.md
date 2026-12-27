# Novelty audit, version 2 (2026-12-26)

**Based on abstracts only.** All five papers named in the roadmap exist on arXiv and match its description. Full reading is required before any of them is cited in a paper or used as a baseline.

| Paper | What it already does | What we can no longer claim |
|---|---|---|
| State-Readout Decoupling, 2612.36436 (22 Dec 2026) | Carries a recurrent hidden state, reads out predictions without feeding them back; gain over autoregressive rollout grows from 8 to 32 points with the horizon | Separating state from read-out; "feeding predictions back compounds errors" |
| Long-Horizon Textual World Modeling, 2610.06637 (Oct 2026) | Structured sparse state changes, rewards on intermediate states, a controlled counterfactual study of sensitivity to future actions | Intermediate supervision; "models ignore future actions" as a new observation |
| Loop, Think, & Generalize, 2604.07822 (Apr 2026) | Recurrent-depth transformers, extrapolation beyond training depth, overthinking | Looping blocks for longer computation |
| PreVision, 2612.04946 (Dec 2026) | Forecasts product outcomes inside the agent's reasoning; better task success | "Predicted outcomes improve decisions" for coding agents |
| CoCo, 2608.04653 (Aug 2026) | Counterfactual consistency losses; same state, several actions evaluation | Generic counterfactual losses; same-state multi-action tests |

## What may still be open

- **Prediction accuracy against decision regret, as a function of delay and dependency depth, with exact ground truth.** The papers above report success or sensitivity; from the abstracts, none varies delay and depth separately. To be checked in the full texts.
- **Rules that change between interventions**, with the rules given in the input.
- **BPPS** (shared state plus a part per branch). Not searched yet. To search: shared-prefix rollouts, difference or residual dynamics, advantage-style decompositions, twin networks for counterfactuals. No originality is assumed.

## Consequence for the plan

Of the backup theses, C (error accumulation and recovery) is closest to published work. B and E have the most room, and depend on a benchmark where states are not trivially exact.

# Search on keeping assumptions through a rollout (2026-12-28)

Done before any result of `BELIEF_EXPERIMENT.md` exists. Its predictions and decision table are unchanged. One evening of searching, not a systematic review. "Partly read" means the sections named; everything else is from the arXiv abstract.

| Paper | Read | What it already does | What we can no longer claim |
|---|---|---|---|
| PETS, Chua et al. 2018, 1805.12114 | Sections 5, 7.2 | One ensemble member per rollout (TS-infinity) against one per step (TS1); only minor differences on control tasks | The distinction itself; `commit` as a method |
| Hewing et al. 2019, 1912.10900 | Abstract | Treating successive evaluations of an unknown dynamics function as independent causes significant error and too little uncertainty; gives samplers that keep the correlation | "Forgetting the rule between steps harms rollouts" as a finding |
| Wen et al. 2021, 2107.09224; Osband et al. 2021, 2107.08924 | Abstract | For a broad class of decisions, accurate marginal predictions are not enough; joint predictions are needed | "Good one-step accuracy does not give good decisions" as a principle |
| Cai, Namkoong, Russo, Zhang 2024, 2405.19466 | Most of sections 2–5, appendix A | Generating outcomes one after another, each conditioned on the earlier ones, acts as posterior sampling; regret is bounded by the prediction loss. Bandits only; states that change are not covered in the parts read | The principle behind `memory` |
| Ye and Namkoong 2024, 2408.03307 | Abstract | Sequence models trained on prediction loss carry beliefs about a hidden concept | Same |
| Bruinsma et al. 2023, 2303.14468 | Abstract | Networks trained on separate predictions give good joint ones when run autoregressively | "No special training is needed" as a surprise |
| Mikulik et al. 2020, 2010.11223 | Abstract | Memory networks trained on many tasks approach Bayes-optimal behaviour, with a matching internal structure | "A recurrent memory learns the belief" |
| DynaMITE-RL, 2402.15957; DALI, 2508.20294 | Abstract | A latent context held fixed within a session; imagined rollouts conditioned on an inferred context | A persistent latent rule as an architecture |
| Posterior-Prior Epistemic Gap, 2611.14955 (Nov 2026) | Abstract | In one driving model, imagined states lose task information that observed states keep; single seed | "Imagination forgets" as a first observation |
| Wang et al. 2025, 2509.22353 | Abstract | When in-context learning appears in world models | In-context world models |

## What this means

**Neither network can be the contribution.** `commit` is known since 2018. `memory` is what theory predicts will work: in the limit of a perfect prediction loss, its rollouts are samples from the exact posterior. If `memory` succeeds, we will have confirmed known theory in a new setting.

## What the search did not find

Absence from a short search is weak evidence.

1. **Failure beyond the training horizon.** The bound of 2405.19466 needs a small loss on the *whole generated sequence*. It says nothing about a belief that must be held longer than in training. Our 16- and 32-step items test this. In the parts read, that paper has no such test.
2. **State that changes.** An imagined value becomes the next input, so an inconsistent assumption changes what is computed later. The bandit work has no such feedback.
3. **Exact measurement.** Regret against an exactly computed best choice, separated by horizon, delay and amount of evidence, together with the share of imagined futures that no rule could explain.

The most defensible paper from this line is a **measurement study**: when do sequence models trained on one-step prediction stop being consistent about a hidden rule, and does that predict bad decisions? That needs a real failure to study. If `memory` stays consistent at 32 steps, this line ends too.

## Still to do before citing anything

- Read 1912.10900, 2107.09224 and 2611.14955 in full, and sections 7–9 of 2405.19466.
- Search for: length generalisation of in-context inference; belief-state probing in recurrent networks; consistency of language-model simulations over long rollouts; Bayes-adaptive planning with learned simulators.
