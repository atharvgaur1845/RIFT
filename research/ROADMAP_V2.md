<!-- Roadmap supplied by the project owner on 2026-12-26. Kept as given; images and link trackers removed. Status and corrections are in THESIS_V2.md. -->

### RIFT: Research roadmap and experimental thesis

Good. We have a research objective now:

Build an agent that can anticipate the downstream consequences of alternative actions, preserve those predictions across long horizons, and choose actions based on the predicted outcomes rather than relying on execution-and-error cycles.

I would organize the research around one principle:

> We should not optimize a model merely to predict the next state. We should optimize it to preserve the information about what different actions will cause, for long enough to make a good decision.

This is the distinction between a predictive model and a useful predictive decision system.

I have inspected the repository branches again. There is an important implementation detail that affects the plan.

### 1\. Repository status: what we have and what remains

As of December 26, 2026:

| Component                            | Status                                | Decision                |
| ------------------------------------ | ------------------------------------- | ----------------------- |
| F1 crossed training                  | Falsified                             | Retire                  |
| Original forward model               | Results established                   | Retain as baseline      |
| Serial computation                   | Three-seed experiments completed      | Retain                  |
| Intermediate-state supervision       | Positive results at four statements   | Retain                  |
| Recurrent Transformer                | Strong short-horizon results          | Extend and diagnose     |
| Long-horizon evaluation              | Incomplete                            | Finish pilot            |
| LLM diagnostic                       | Implementation and manifests prepared | Keep secondary          |
| Counterfactual decision architecture | Not yet established                   | Main research direction |

### Three observations that should drive the next experiments

First: A4 is already surprisingly efficient.

The 1.6M-parameter recurrent model with intermediate-state supervision reaches 100% in the reported four-statement experiment, including the independent 40,000-program audit. But this environment is effectively solved, so further optimization there is low value.

Second: the long-horizon experiment is not finished.

The `exp/long-horizon` branch contains two completed position/model pilots:

* TS with relative positions.

* US with relative positions.

The other planned pilot configurations are not present in the committed results. The existing results show TS at 56.0% on 16 statements and US at 6.9%, but this is only one seed on validation data. There is also a hardware/precision mismatch: these first two runs used the laptop, while subsequent planned runs use CPU FP32 on the cluster.

We need to fix that comparison before drawing conclusions.

Third: the LLM diagnostic is no longer just a basic prototype.

The `exp/llm-diagnostic` branch now has:

* Checkpointed inference.

* Restart handling.

* Model fingerprinting.

* Opaque-symbol conditions.

* Cluster-aware statistical analysis.

* SLURM submission scripts.

* Smoke-test artifacts.

However, I do not see completed model-response result files in the current branch comparison. It remains an infrastructure-ready experiment, not an established scientific finding.

I would not make it the central project.

Sources: [Serial experiments](https://github.com/atharvgaur1845/RIFT/tree/exp/serial-computation), [long-horizon experiments](https://github.com/atharvgaur1845/RIFT/tree/exp/long-horizon), [LLM diagnostic](https://github.com/atharvgaur1845/RIFT/tree/exp/llm-diagnostic).

### 2\. The precise research thesis

I propose the following working thesis.

Proposed thesis

### Counterfactual Consequence Fidelity

A predictive reasoning system must preserve the action-specific consequences of alternative interventions across successive computational transitions, and those predictions must remain sufficiently accurate to support downstream decisions.

Research objective

Develop and evaluate predictive mechanisms that improve long-horizon counterfactual fidelity and intervention selection under unfamiliar, compositional dynamics.

This is a working research formulation, not a novelty claim.

I want to distinguish four capabilities:

| Capability              | Question                                                   |
| ----------------------- | ---------------------------------------------------------- |
| State prediction        | What state will follow?                                    |
| Consequence prediction  | What changes because of this intervention?                 |
| Counterfactual fidelity | How do the outcomes of alternative interventions differ?   |
| Decision usefulness     | Does that predicted difference lead to the correct choice? |

The fourth capability is our ultimate objective.

The first three are the computational requirements we need to investigate.

### The central mathematical formulation

Suppose the agent has a current state , a rule system , and two possible plans and .

The predictive mechanism should estimate:

p_\\theta(S^A_{1:H}\\mid s_0,r,A)

and

p_\\theta(S^B_{1:H}\\mid s_0,r,B)

But we need more than two independent predictions.

We need to preserve the intervention-dependent difference:

\\Delta_t^{A,B}=S_t^A-S_t^B

For discrete state spaces, this can be a structured difference rather than numerical subtraction.

The model must predict:

* Which parts of the state change under A.

* Which parts change under B.

* Where their predicted trajectories diverge.

* Whether those differences persist or propagate.

* Whether they alter the final objective.

* Whether the model has enough confidence to select between A and B.

Decision quality can then be defined as:

\\hat a =
\\arg\\max_{a\\in\\{A,B,\\ldots\\}}
\\mathbb E_{\\hat S^a}\[U(\\hat S^a)\]

with actual decision regret:

\\operatorname{Regret}
=
U(S^{a^\*})-U(S^{\\hat a})

where is the best intervention according to the reference environment.

This last equation is particularly important. We should measure whether the predictive model makes better decisions, not simply whether it predicts states accurately.

### 3\. What the new literature changes

I would make four papers mandatory reading before designing our primary method.

1\. [State–Readout Decoupling for Latent World Models](https://arxiv.org/abs/2612.36436)

Xianxin Lai et al., December 22, 2026.

The authors separate the recurrent hidden-state carrier from the planner-facing predicted latent. This avoids feeding a potentially inaccurate readout back into the next transition.

They report improved goal-reaching results across seven of eight backbone-task settings.

RIFT implication: this is an extremely close conceptual and architectural precedent for the recurrent prediction work. A generic hidden-state/readout separation cannot be our claimed invention. We must benchmark it directly. arxiv.org

2\. [Long-Horizon Textual World Modeling through Structured Reasoning](https://arxiv.org/abs/2610.06637)

Fangxin Wang et al., October 2026.

Uses sparse state-change reasoning, intermediate predictive rewards and multi-step state prediction.

Its controlled experiments examine whether predictions remain sensitive to future actions.

RIFT implication: merely introducing intermediate consequence supervision and structured state predictions is insufficient novelty. arxiv.org

3\. [Loop, Think, & Generalize](https://arxiv.org/abs/2604.07822)

Kohli et al., 2026.

Investigates systematic generalization and recurrence-depth extrapolation. It also identifies overthinking as a limitation.

RIFT implication: a paper claiming that looping shared Transformer blocks improves long-horizon computation would overlap heavily with this work. rt.cindy.cat

4\. [Predict the Product, Not the Observation](https://arxiv.org/abs/2612.04946)

Li et al., December 3, 2026.

PreVision predicts product-level code outcomes and incorporates forecasts into agent decisions.

RIFT implication: simply showing that predicted downstream software outcomes improve coding decisions is also no longer a sufficiently novel headline. ArcXiv

There is another paper worth reading closely: [Overcoming Statistical Bias in Action-Controllable World Models](https://arxiv.org/abs/2608.04653). Its CoCo framework explicitly tests whether predicted outcomes genuinely respond to alternative actions rather than exploiting statistical shortcuts. This is directly relevant to how we construct counterfactual tests. arxiv.org

My conclusion from this literature: we should stop looking for novelty in recurrence, intermediate supervision, future-state prediction or generic counterfactual losses. We need to investigate a more specific failure in how predictive state information is preserved and used for decisions.

### 4\. An important architectural finding in the existing code

Before designing the next model, I found something that I consider more important than the current accuracy numbers.

Look at [src/rift/serial.py](https://github.com/atharvgaur1845/RIFT/blob/exp/serial-computation/src/rift/serial.py) and [src/rift/horizon.py](https://github.com/atharvgaur1845/RIFT/blob/exp/long-horizon/src/rift/horizon.py).

Your recurrent model roughly follows:

```text
Initial state + rules + entire program
                  |
                  v
            Token embeddings
                  |
                  v
          Shared Transformer blocks
                  |
                  v
            Read state tokens
                  |
                  v
          Predict intermediate state
                  |
                  v
          Repeat shared blocks
```

There is an important detail:

The entire program remains visible to the Transformer at every recurrent iteration.

The current model does not explicitly consume exactly one instruction or action at each transition. It repeatedly processes the representation of the complete program and reads out the state tokens at successive computational depths.

That is a legitimate architecture for implicit iterative computation.

But it does not establish that the model has learned a general action-conditioned transition mechanism of the form:

s_{t+1}=F(s_t,a_t,r)

It might instead be learning to execute the entire program through repeated global computation over its representation.

This distinction is fundamental.

We need to separate two capabilities:

* Global computation: given the whole problem, iteratively compute its answer.

* Predictive dynamics: given the current state and a proposed intervention, predict the state that follows, repeatedly composing those predictions.

The latter is much closer to the world model you want.

I would make this distinction the first major experimental investigation.

It also means we must compare the current architecture against State–Readout Decoupling rather than claim that separating hidden computation from output prediction is new.

### 5\. Stagewise experimental plan

I would organize RIFT into eight stages. Each stage has a question, experiments, deliverables and a decision gate.

### Stage 0 — Freeze the existing evidence and complete the outstanding pilots

First action

Objective: establish a trustworthy experimental baseline.

### Experiment 0.1 — Complete long-horizon pilot

The existing protocol has six essential pilot configurations:

| Configuration           | Purpose                                               |
| ----------------------- | ----------------------------------------------------- |
| TS + relative positions | Shared-weight network with intermediate supervision   |
| US + relative positions | Separate-weight control with intermediate supervision |
| TS + random positions   | Positional generalization                             |
| US + random positions   | Positional control                                    |
| T + selected positions  | Shared weights without intermediate supervision       |
| U + selected positions  | Separate weights without intermediate supervision     |

The first two have been completed on the laptop, using bfloat16. The planned remaining runs use CPU FP32.

I would preserve those results and create separate run directories for reproducible CPU FP32 runs of TS-relative and US-relative too.

Do not overwrite the old runs.

Then run all configurations with:

* Identical data-generation seeds.

* Identical training examples.

* Identical training updates.

* The same numerical precision.

* Recorded hardware.

* Identical evaluation sets.

The first objective is to decide whether recurrence and intermediate supervision are genuinely useful outside the four-statement setting.

### Experiment 0.2 — Compute fairness

The existing comparison has a potential confound.

At 16 statements:

* T applies 32 Transformer blocks.

* U applies 16 Transformer blocks.

The recurrent model has twice as many block applications.

Its advantage may therefore partly result from additional inference computation.

Add these controls:

| Model | Parameter sharing | Block applications at length 16 |
| ----- | ----------------- | ------------------------------- |
| T-8   | Shared            | 16                              |
| T-16  | Shared            | 32                              |
| U-16  | Unshared          | 16                              |
| U-32  | Unshared          | 32                              |

Report both parameter count and actual inference FLOPs.

We need two comparisons: matched computational cost and matched parameter budget. Neither alone completely isolates the benefit of recurrence.

### Experiment 0.3 — Establish the actual length generalization curve

Extend evaluation to:

L\\in\\{4,8,12,16,24,32\\}

Do not train on lengths beyond eight in the primary extrapolation setting.

Report accuracy by:

* Program length.

* Dependency depth.

* Accumulation versus overwrite.

* Read-after-write dependency.

* Write-after-write dependency.

* Reversal difficulty.

One particularly important precaution: construct programs with nontrivial dependencies at longer lengths. Otherwise, a model could exploit short dependency chains inside long programs.

Stage 0 exit criterion: complete, comparable results and a precise characterization of the long-horizon failure.

### Stage 1 — Diagnose why predictive computation fails

This is the most important experimental stage.

I would rather spend significant experimental effort here than immediately implement a new neural architecture.

Our objective is to identify the exact source of predictive failure.

### Experiment 1.1 — Teacher-forced versus free-running prediction

Build an explicit one-step transition interface:

\\hat{s}_{t+1}=F_\\theta(s_t,r,a_t)

Train the model on individual transitions.

Then evaluate it in two conditions.

Condition A — Teacher-forced rollout

Ground-truth state

Predict

Ground-truth state supplied to next step

The model receives the correct state at every transition.

Condition B — Free-running rollout

Initial state

Predict

Feed into the next transition

Predict

The model must live with its own prediction errors.

Measure:

E_{\\text{compounding}}(H)
=
E_{\\text{free}}(H)-E_{\\text{teacher}}(H)

This is a diagnostic quantity, not a complete causal decomposition.

Interpretation:

| Result                                            | Likely explanation                                    |
| ------------------------------------------------- | ----------------------------------------------------- |
| Both conditions perform poorly                    | Local transition function is not sufficiently learned |
| Teacher-forced is high, free-running deteriorates | Prediction errors compound                            |
| Both are high, but decisions are poor             | Evaluation or decision mechanism is inadequate        |
| Performance collapses only under OOD rules        | Rule grounding or dynamics generalization problem     |

This experiment will tell us which part of the system needs research.

### Experiment 1.2 — Oracle state-refresh intervention

This is a very useful causal diagnostic.

During free-running prediction, periodically replace the predicted state with the correct state.

Test:

k\\in\\{1,2,4,8,\\infty\\}

where represents the number of steps between state refreshes and means no refresh.

For example:

* Refresh every step.

* Refresh every two steps.

* Refresh every four steps.

* Never refresh.

Measure whether the error falls sharply after refreshing.

If periodic refresh produces a substantial recovery, accumulated state error is an important bottleneck.

This intervention is only for diagnosis initially. We cannot count oracle refresh as an autonomous-model achievement.

### Experiment 1.3 — Global-input versus instruction-conditioned computation

This is the architectural experiment motivated by the code inspection.

Compare:

G1: Existing full-program loop

The entire program is visible in every iteration.

G2: Explicit instruction-conditioned transition

Each transition receives only:

* Current predicted state.

* Current rule representation.

* Current instruction/action.

* Current program counter.

It predicts the next state, advances the program counter and repeats.

G3: Full-program recurrent predictor

The model receives the entire future action sequence, but maintains a recurrent hidden-state carrier.

G4: State-readout decoupled rollout

Adapt the recently published SRD architecture to the DSL: recurrent hidden state evolves, and an independent shared readout predicts each future state without feeding predicted readouts into subsequent transitions.

G2 tests explicit sequential execution. G3 tests sequence-conditioned prediction. G4 tests the state/readout separation hypothesis.

These are distinct conditions.

### Experiment 1.4 — Hidden-state representation diagnostics

For the recurrent model, save the hidden state after every iteration.

Train lightweight probes to recover:

* Current register values.

* Current instruction index.

* Relevant rule clauses.

* Whether each variable was modified.

* Branch identity.

* Difference between two candidate future trajectories.

Then apply controlled ablations.

For example, remove or perturb an instruction token or a state token and measure downstream prediction changes.

The distinction we want to investigate:

Does the recurrent representation actually contain the information needed for future decisions, or does it progressively discard that information?

A successful probe does not prove that the model causally uses the decoded information, so we should combine probes with interventions.

### Stage 1 decision matrix

At the end of this stage, we should have an actual diagnosis.

| Observed failure                                             | Research direction                             |
| ------------------------------------------------------------ | ---------------------------------------------- |
| Local transition errors                                      | Better rule-conditioned transition learning    |
| Error compounding                                            | Predictive-state stability or correction       |
| Global-input model succeeds, explicit transition model fails | Better sequential state propagation            |
| States are accurate but branch distinctions disappear        | Counterfactual branch preservation             |
| States and branch predictions are accurate but rankings fail | Decision/value prediction                      |
| Failure appears only beyond training horizon                 | Compute allocation and extrapolation mechanism |

Do not design the final architecture before this stage is complete.

### Stage 2 — Build RIFT-Bench 2.0: a proper counterfactual benchmark

Objective: measure whether the model understands what different interventions cause, rather than simply whether it can predict the final output of a program.

The existing DSL is a good foundation. We should substantially improve its evaluation design rather than discard it.

### 2.1 Separate the independent difficulty dimensions

The previous benchmark mixes program length and dependency depth.

We should generate a factorial evaluation design.

| Dimension            | Conditions                                 |
| -------------------- | ------------------------------------------ |
| Program length       | 4, 8, 12, 16, 24, 32                       |
| Dependency depth     | 1, 2, 4, 8, 12, 16                         |
| Write semantics      | Overwrite, accumulate                      |
| Dependency structure | Independent, chain, fan-out, fan-in, mixed |
| Rule distribution    | Seen, compositional OOD, unseen primitives |
| Intervention effect  | Immediate, delayed, interacting            |
| Observability        | Full rules, partially specified rules      |

Not every combination is possible. The generator should construct valid combinations and report their counts.

### 2.2 Introduce delayed-consequence problems

This is especially important for our research thesis.

Imagine two candidate interventions that produce almost identical immediate states.

But one changes a variable used by a later sequence of operations.

The other does not.

Candidate A

Intervention changes variable .

Intermediate state looks nearly identical.

Later operations read .

Final outcome changes.

Candidate B

Intervention changes an unrelated variable.

Similar immediate prediction.

Later operations never consume that variable.

Final outcome remains effectively unchanged.

Construct examples in which the consequences diverge only after subsequent transitions.

Vary .

This tests whether the model preserves action-specific information over time.

### 2.3 Build counterfactual trajectory pairs

Every candidate pair should start from exactly the same state and share the same history up to the intervention point.

Formally:

S_{0:k}^{A}=S_{0:k}^{B}

After the intervention:

a_k^A\\neq a_k^B

The ground-truth trajectories then follow:

S_{k+1:H}^{A}\\neq S_{k+1:H}^{B}

where the trajectories actually differ.

Verify the common prefix using the independent interpreter.

This avoids spurious differences from data-generation mistakes.

### 2.4 Introduce more difficult evaluation splits

I would create six separately reported test sets:

* Length OOD: trained on 2–8 statements, evaluated on 12–32.

* Dependency OOD: unfamiliar dependency graph structures.

* Rule-composition OOD: familiar primitives assembled into unseen combinations.

* Semantic OOD: unseen operator meanings explicitly defined in the prompt.

* Delayed-effect OOD: candidate actions whose important effects appear far downstream.

* Distractor OOD: additional irrelevant operations and repeated variables that must not corrupt relevant state tracking.

Partial observability should be a separate track. Do not mix inference from missing rules with inference under fully specified rules.

A further important principle: we cannot claim the model has discovered an unknown law if it receives no identifying evidence. For partially specified rules, provide observations or calibration examples that make the competing hypotheses distinguishable.

### 2.5 New evaluation metrics

This benchmark needs a stronger metric suite than final-state accuracy.

| Metric                        | What it measures                                                     |
| ----------------------------- | -------------------------------------------------------------------- |
| Intermediate state accuracy   | Accuracy after every transition                                      |
| Final state accuracy          | Correct complete final state                                         |
| Counterfactual delta accuracy | Whether the difference between branches is predicted correctly       |
| Action sensitivity            | Whether changing the intervention changes the forecast appropriately |
| Branch preservation           | Whether intervention-specific differences survive over time          |
| Trajectory ranking            | Whether the model correctly ranks competing futures                  |
| Decision regret               | Utility lost through selecting the wrong intervention                |
| Calibration                   | Whether confidence corresponds to actual reliability                 |
| Oracle-call efficiency        | How many exact checks are needed to reach a given success rate       |

For the main research objective, I would nominate long-horizon decision regret as the primary metric, with counterfactual delta accuracy as a major explanatory metric.

We should not let a high next-state accuracy score obscure a model that repeatedly chooses the wrong future.

### 6\. Stage 3 — Model comparison before proposing a new architecture

This stage should be an architectural benchmark, not an architecture invention contest.

Implement the following models.

| ID  | Architecture                                     | Research purpose                                     |
| --- | ------------------------------------------------ | ---------------------------------------------------- |
| M0  | Direct final-state Transformer                   | Original baseline                                    |
| M1  | Current RIFT recurrent Transformer               | Existing recurrent baseline                          |
| M2  | Recurrent Transformer + intermediate supervision | Existing A4/TS family                                |
| M3  | Autoregressive one-step transition model         | Explicit state-feedback baseline                     |
| M4  | SRD-style hidden-state carrier + shared readout  | Recent state/readout decoupling baseline             |
| M5  | Full-sequence multi-step predictor               | LHTWM-style predictive baseline                      |
| M6  | Direct intervention/value scorer                 | Does prediction help beyond direct decision scoring? |
| M7  | Exact interpreter                                | Reference upper bound                                |

For the strongest baselines, preserve matched training data, model sizes where possible, and inference budgets.

The model comparisons must include both trained-horizon performance and OOD-horizon performance.

### Important ablation design

For the recurrent and transition models, vary:

* Final-state-only supervision.

* Intermediate-state supervision.

* Shared versus unshared parameters.

* Full-program versus instruction-conditioned input.

* Readout feedback versus latent hidden-state carry.

* Single-branch versus paired-branch training.

Use the exact same evaluation examples for all models.

Why this stage matters: if SRD-style state/readout separation already solves the problem, there is no reason to invent a more complicated architecture. We should then investigate the remaining counterfactual decision failure rather than pretend that the underlying transition model is novel.

### 7\. Stage 4 — The architecture I would investigate if the diagnostics support it

This is where we move from evaluating established architectures to testing a possible RIFT contribution.

My candidate is provisionally called:

Branch-Preserving Predictive State (BPPS).

This is an experimental concept, not a claim of originality. It needs another focused novelty audit against counterfactual world models, causal state representations and shared-prefix latent dynamics.

### 7.1 The motivation

Suppose two candidate interventions originate from exactly the same situation.

A conventional approach can maintain two independent future representations.

But a long trajectory has:

* A large portion that both alternatives share.

* A portion that is specific to each intervention.

* A growing difference between their downstream consequences.

I want to investigate whether explicitly representing these two kinds of information improves predictive reliability.

### 7.2 Candidate representation

At a shared decision point, encode the common state:

h_k^{\\text{shared}}=E(s_k,r)

For every candidate branch , maintain a branch-specific representation:

d_k^b = D(a_k^b)

Advance the shared context and the branch-specific state separately:

h_{t+1}^{\\text{shared}}
=
F_s(h_t^{\\text{shared}},r)d_{t+1}^{b}
=
F_b(d_t^b,h_t^{\\text{shared}},a_t^b,r)

Then predict the actual branch state:

\\hat s_{t+1}^{b}
=
R(h_{t+1}^{\\text{shared}},d_{t+1}^{b})

And predict a branch-specific effect:

\\widehat{\\Delta s}_{t+1}^{A,B}
=
G(h_{t+1}^{\\text{shared}},
d_{t+1}^{A},
d_{t+1}^{B})

This is a hypothesis about factorizing common and intervention-specific information.

It may help prevent the distinctive effects of candidate actions from being lost in a long recurrent computation.

But there are alternatives that may be simpler and better. The full design should be selected only after the ablations establish that this decomposition is useful.

### 7.3 Candidate training objectives

Start with trajectory supervision:

\\mathcal L_{\\text{trajectory}}
=
\\sum_{b,t}w_t
\\ell(\\hat s_t^b,s_t^b)

Then investigate an intervention-difference loss:

\\mathcal L_{\\text{difference}}
=
\\sum_t v_t
\\ell_\\Delta(
\\widehat{\\Delta s}_t^{A,B},
\\Delta s_t^{A,B})

And a decision-ranking loss:

\\mathcal L_{\\text{decision}}
=
\\max(0,m-y(q_A-q_B))

where indicates the correct preference and is a margin.

Finally:

\\mathcal L
=
\\mathcal L_{\\text{trajectory}}
+
\\lambda_\\Delta\\mathcal L_{\\text{difference}}
+
\\lambda_q\\mathcal L_{\\text{decision}}

Do not assume this combined objective is superior. Each component must first be tested separately.

There is a particularly important connection to our F1 failure: simply crossing rule and intervention examples or introducing an interaction loss did not help the original predictor. BPPS must demonstrate that it captures useful trajectory differences, not merely add another interaction term.

### 7.4 A fourth component: predictive integrity

I would also test a reliability signal:

u_t^b =
U_\\theta(h_t^{\\text{shared}},d_t^b)

This should estimate whether the predicted branch state remains reliable.

The decision controller could then:

* Accept an intervention when predictions are reliable.

* Request additional computation when uncertainty is high.

* Seek an exact verification when the predicted decision is sensitive to uncertainty.

* Reject a candidate when the predicted consequences violate constraints.

Do not use raw softmax confidence as a substitute for calibrated uncertainty.

For now, this module is an ablation candidate, not a required component.

### 8\. Stage 5 — Test whether prediction actually improves decisions

This is where the work needs to move beyond a model-performance paper.

The architecture should be evaluated as part of an actual decision system.

Give the model:

* A current problem state.

* A goal.

* Constraints.

* Multiple candidate actions or intervention sequences.

It must generate predicted futures, choose an intervention and provide a calibrated assessment of its confidence.

Compare five decision systems:

| System | Decision strategy                                             |
| ------ | ------------------------------------------------------------- |
| D0     | Original LLM/policy chooses directly                          |
| D1     | LLM chooses after prompted self-critique                      |
| D2     | Direct learned value scorer                                   |
| D3     | Predictive transition model followed by trajectory scoring    |
| D4     | BPPS, if the candidate mechanism survives earlier experiments |

Keep the candidate set, input information and computational budget identical.

### Three critical experiments

Experiment 5A — Prediction and choice consistency

Does the model choose the candidate that its own predicted outcomes imply is best?

Experiment 5B — Counterfactual reversal

Can the model change its choice when only the supplied rules or relevant intervention consequences change?

Experiment 5C — Adversarially selected actions

Can the policy find actions that exploit weaknesses in its predictor?

This third experiment is important. A planner may deliberately choose actions for which its internal model is confidently wrong.

Evaluate model performance on both randomly sampled candidates and candidates actually selected by its own planner.

### Decision metrics

The principal metric:

\\operatorname{Regret}
=
U(S^{a^\*})-U(S^{\\hat a})

Also report:

* Success rate.

* Correct intervention selection.

* Regret versus prediction confidence.

* Calibration on planner-selected candidates.

* Inference compute.

* Exact verification calls.

* Performance under OOD rule combinations.

The actual result we want is not merely a better predictor.

It is a more reliable decision-maker.

### 9\. Stage 6 — External validation

I would keep the symbolic environment as the first controlled testbed.

Once the mechanism works, introduce one external domain.

I recommend comparing two candidates before committing.

Physics and robotics

Predict the consequences of alternative control sequences in a simulator with exact trajectory logging.

Software engineering

Predict downstream program-state changes from alternative code patches.

My preference would be a controlled physical simulation first, with software engineering as the second option if simulator setup or reproducibility becomes a problem.

A physics environment gives us a useful distinction:

* The agent knows its action.

* It observes an estimated physical state.

* It does not necessarily know the exact transition dynamics.

* Its world model predicts future states.

* The simulator provides the ground truth.

However, a strong simulation benchmark must account for sensor noise, imperfect state estimation and changes in dynamics.

We should not make the predictor's job artificially easy by giving it all the simulator's hidden parameters.

The key question becomes:

Can the model anticipate the consequences of alternative actions when the environment dynamics are unfamiliar but there is sufficient evidence to learn them?

That would bring RIFT much closer to your original neuroscience-inspired idea.

### 10\. Stage 7 — Statistical validation and falsification

This stage must be designed before the confirmatory test data is opened.

I want the experimental protocol to be stronger than the original F1 study, particularly because we now have evidence of large seed and structural effects.

### 10.1 Experimental hierarchy

Use three levels of evaluation:

* Training seeds: independent parameter initializations and data orders.

* Rule-system families: independently generated semantic systems.

* Program families: independent structural and dependency configurations.

Do not treat 50,000 programs sharing the same underlying rule system as 50,000 independent experimental units.

Report cluster-aware uncertainty estimates.

### 10.2 Statistical requirements

For the main experiments:

* Minimum five independent training seeds.

* Aim for ten where compute permits.

* Cluster bootstrap over program and rule families.

* Paired comparisons on identical test examples.

* Confidence intervals and effect sizes.

* Multiple-comparison correction for secondary confirmatory hypotheses.

* Complete reporting of per-seed outcomes.

* Explicit compute and parameter budgets.

Use validation results for architecture selection.

Generate a new sealed final test set. The previous test family has already been opened during F1 and its audit, so it should not be presented as an untouched confirmatory test for the new work.

### 10.3 Go/kill criteria

I would establish these provisional criteria before training the final candidate.

GO

Method hypothesis supported

The proposed method:

* Improves OOD decision accuracy or reduces decision regret compared with the strongest baseline.

* Has a confidence interval that excludes zero improvement.

* Demonstrates better counterfactual effect prediction.

* Retains competitive IID performance.

* Shows the improvement at a matched inference budget.

* Replicates across independent seeds and rule families.

INCONCLUSIVE

Promising but unresolved

Prediction improves, but:

* Decision improvement is uncertain.

* Results vary substantially across semantic families.

* There is insufficient statistical power.

* The model is too sensitive to one particular data distribution.

KILL

Method hypothesis rejected

The improvement:

* Disappears at matched compute.

* Is not replicated.

* Is explained by more training data or deeper networks.

* Improves state prediction but not decision quality.

* Depends on a particular benchmark shortcut.

The numerical practical-effect threshold should be set after the validation pilot and power analysis, then frozen before final evaluation.

I would not repeat F1's mistake by selecting a threshold after inspecting the test results.

### 11\. The backup research theses

This is probably the second most important part of the plan.

We must not make the entire project depend on BPPS working.

I want five legitimate publication paths, ranked by their scientific value.

### Thesis A — Main method paper

Preferred outcome

Working title:

Preserving Counterfactual Consequences for Long-Horizon Decision-Making

### Central claim

Explicitly preserving shared state and intervention-specific trajectory information improves long-horizon counterfactual predictions and downstream action selection under compositional distribution shift.

### Potential contributions

* A new predictive-state mechanism, if the novelty audit supports it.

* A counterfactual trajectory benchmark.

* Evidence separating state prediction accuracy from decision quality.

* Demonstrated improvement on an external environment.

This is the strongest outcome.

But it requires genuine improvement over SRD, LHTWM, CoCo and the other relevant methods.

### Thesis B — The prediction–decision gap

Strong backup

Working title:

When Accurate World Models Make Bad Decisions: Evaluating Counterfactual Fidelity Across Prediction Horizons

Suppose we find:

* The model achieves high next-state accuracy.

* Its trajectory accuracy remains reasonable.

* But its predicted difference between alternative interventions becomes unreliable.

* Consequently, its decisions deteriorate.

That would be an interesting result.

We could establish that conventional trajectory prediction metrics are insufficient to measure decision usefulness.

The paper would focus on:

* Counterfactual outcome preservation.

* Decision regret.

* Prediction/decision correlation.

* Horizon-dependent branch divergence.

* Failure analysis across architectures.

This does not require BPPS to outperform all baselines.

The key requirement is a robust, generalizable empirical finding.

### Thesis C — Error accumulation and predictive-state recovery

Mechanism-focused backup

Working title:

Understanding and Correcting Predictive-State Degradation in Recurrent Reasoning Models

Suppose the teacher-forced versus free-running experiment identifies substantial error accumulation.

Suppose oracle refreshes repeatedly recover performance.

We could then investigate a learned predictive-state correction mechanism.

The contribution would be:

* Identifying the relevant failure mechanism.

* Quantifying how errors propagate through recurrent predictive computation.

* Testing a method that maintains or repairs predictive state.

* Demonstrating improved long-horizon performance.

This is a more focused problem than the original universal consequence-prediction ambition.

### Thesis D — Selective predictive verification

Practical backup

Working title:

Knowing When to Trust an Imagined Future: Uncertainty-Aware Verification for Predictive Agents

Suppose state prediction is imperfect, but we discover that the model can identify which candidate futures are unreliable.

We could build a controller that selectively invokes an exact simulator or verifier.

The objective:

\\min \\mathbb E\[\\text{verification cost}\]

subject to:

P(\\text{decision error})\\leq\\epsilon

This is useful when exact execution is expensive.

But uncertainty-aware verification already has relevant prior work, so the contribution must be more specific than simply adding an uncertainty head.

### Thesis E — Benchmark and diagnostic paper

Final research backup

Working title:

RIFT-Bench: Testing Long-Horizon Counterfactual Consequence Fidelity in Predictive Reasoning Systems

Suppose no new architecture works, but our benchmark reveals systematic failures across existing models.

A benchmark paper can still contribute:

* Carefully controlled paired interventions.

* Delayed-effect tasks.

* Compositional rule shifts.

* Independent exact oracles.

* Horizon-dependent counterfactual metrics.

* Competitive open-source baselines.

* Comprehensive error taxonomy.

A benchmark becomes valuable when the task measures a previously inadequately measured capability, not just because it contains many examples.

### Fallback decision table

| Experimental outcome                                  | Research direction |
| ----------------------------------------------------- | ------------------ |
| BPPS improves prediction and decisions                | Thesis A           |
| Prediction improves but decision quality does not     | Thesis B           |
| Free-running errors compound substantially            | Thesis C           |
| Prediction confidence identifies unreliable decisions | Thesis D           |
| Existing systems reveal reproducible failures         | Thesis E           |
| No meaningful result survives controls                | Stop and redesign  |

I would rather abandon a weak hypothesis than construct a paper around results that do not support it.

### 12\. The parallel research workstreams

We can use multiple coding and research agents, but their tasks must be independent.

I would set up the following workstreams.

| Workstream      | Responsibility                                                           | Deliverable                |
| --------------- | ------------------------------------------------------------------------ | -------------------------- |
| A — Literature  | Compare SRD, LHTWM, CoCo, recurrent Transformers and causal world models | LITERATURE_GAP_2.md        |
| B — Diagnostics | Teacher-forcing, free-running, state refresh and hidden-state probing    | DIAGNOSTIC_REPORT.md       |
| C — Benchmark   | Delayed-effect counterfactual data and controlled splits                 | RIFT_BENCH_2_SPEC.md       |
| D — Baselines   | Current RIFT, explicit transitions, SRD-style and direct scorer          | Baseline results           |
| E — Method      | BPPS prototype only after diagnostic approval                            | Architecture and ablations |
| F — Evaluation  | Metrics, uncertainty, statistical testing, reproducibility               | Evaluation report          |

Integration rule: no agent should change the same model implementation or evaluation configuration as another agent.

In particular, Workstream E must not independently invent training objectives before Workstream B establishes the failure mechanism.

### Suggested branch structure

```text
main
  |
  +-- exp/long-horizon             (preserve historical results)
  |
  +-- exp/llm-diagnostic           (secondary diagnostic)
  |
  +-- exp/consequence-diagnostics  (Stage 1)
  |
  +-- exp/rift-bench-2             (Stage 2)
  |
  +-- exp/predictive-baselines     (Stage 3)
  |
  +-- exp/bpps                     (Stage 4)
```

I would branch the new work from the latest long-horizon implementation, retaining the exact historical experiment artifacts.

Do not merge incomplete experimental branches into `main` merely to tidy the repository.

### 13\. Exact execution sequence

Here is the order I would enforce.

* Freeze the experimental history

    Preserve serial results, the original F1 falsification and all partial long-horizon pilots.

* Finish the position/model pilots

    Reproduce the relative-position results under one hardware/precision configuration, finish random-position runs, and apply the predetermined pilot-selection rule.

* Create the new diagnostic harness

    Teacher-forced, free-running, oracle-refresh and explicit-instruction-conditioned evaluation.

* Build the new counterfactual data generator

    Long dependency chains, delayed action effects, shared-prefix trajectories and locked OOD splits.

* Run architectural comparisons

    Current RIFT, explicit transition predictor, recurrent hidden-state predictor, SRD-style baseline and direct scorer.

* Identify the specific failure

    Establish whether the bottleneck is prediction, state propagation, branch preservation or decision quality.

* Select one new mechanism

    BPPS only if branch-specific information is actually the identified bottleneck; otherwise choose a correction or control mechanism appropriate to the evidence.

* Run a preregistered falsification experiment

    Use a new, sealed semantic-family test set.

* Evaluate actual intervention selection

    Measure regret, success, counterfactual fidelity and calibration.

* External validation and paper decision

    Test transfer to a physical simulator or software environment, then select the strongest defensible thesis.

### Immediate engineering backlog

These are the first concrete tasks I would give the agents:

| Priority | Task                                                             | File or artifact             |
| -------- | ---------------------------------------------------------------- | ---------------------------- |
| P0       | Reproduce missing long-horizon pilots under consistent precision | experiments/results/horizon/ |
| P0       | Add one-step transition interface                                | src/rift/transition.py       |
| P0       | Build teacher-forced/free-running evaluator                      | src/rift/diagnostics.py      |
| P0       | Add periodic oracle refresh                                      | src/rift/diagnostics.py      |
| P1       | Build delayed-effect paired-trajectory generator                 | src/rift/counterfactual.py   |
| P1       | Add counterfactual delta and regret metrics                      | src/rift/evaluation/         |
| P1       | Introduce fresh held-out rule families                           | src/rift/data/               |
| P2       | Reproduce SRD-style baseline                                     | src/rift/models/srd.py       |
| P2       | Introduce BPPS only after Stage 1                                | src/rift/models/bpps.py      |

Do not add `bpps.py` just because the proposed architecture looks appealing. It should exist only after the diagnostic results motivate it.

### 14\. What the eventual paper should establish

I want us to aim for a paper with three levels of evidence.

Level 1 — A capability gap

Demonstrate that models can predict individual transitions correctly but fail to preserve action-dependent consequences across long trajectories.

Level 2 — A mechanism

Demonstrate that a specific architectural or training mechanism preserves those consequences better than strong existing alternatives.

Level 3 — A decision improvement

Demonstrate that this improvement leads to lower decision regret and better intervention selection on genuinely unfamiliar tasks.

The desired contribution stack:

Scientific finding

What existing predictive systems fail to preserve

Predictive mechanism

How the proposed system preserves or recovers consequence information

Benchmark

How to measure counterfactual fidelity across horizons

Decision evidence

Why the mechanism actually improves intervention selection

External generalization

Evidence beyond the original synthetic DSL

A possible final title:

Beyond Next-State Accuracy: Preserving Counterfactual Consequences for Long-Horizon Decision-Making

The eventual paper should not claim that we have built a human-like predictive brain or solved general scientific discovery.

It should establish one specific, measurable capability, demonstrate a mechanism that improves it, and show why that capability matters for decisions.

That is a defensible research contribution.

### 15\. What I would do immediately

My recommendation is to launch only the first two workstreams initially:

Workstream 1: finish and validate the long-horizon experiments.

Workstream 2: implement the teacher-forced versus free-running diagnostic and the explicit one-instruction transition interface.

Do not launch BPPS training yet. Do not spend additional compute on F1. Keep F3 as an optional side diagnostic.

I would also create these four documents before the next training run:

```text
research/
├── THESIS_V2.md
├── DIAGNOSTIC_EXPERIMENTS.md
├── RIFT_BENCH_2_SPEC.md
└── NOVELTY_AUDIT_V2.md
```

The first document should define the research objective. The second should specify how to isolate failure mechanisms. The third should define the benchmark. The fourth should compare the candidate contribution against SRD, LHTWM, CoCo and related work.

### One question before we execute Stage 0

The GitHub repository still shows only two completed long-horizon pilot result files.

Have the T/U and random-position runs on Sharanga actually finished, or are they still queued?

That determines whether we should first recover existing results or rerun the pilot under a consistent hardware and precision configuration.

I want us to proceed experimentally: one established result, one hypothesis, one controlled experiment, then the next architectural decision. No more architecture-first development.
