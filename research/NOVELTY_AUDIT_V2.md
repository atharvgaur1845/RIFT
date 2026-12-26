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
