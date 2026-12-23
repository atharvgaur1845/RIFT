# Problem formulation

## Objects

| Symbol | Meaning |
|---|---|
| s ∈ S | State: variable assignment over a finite domain (Z_10 in the prototype) |
| r = (c_1, …, c_m) ∈ R | Rule system: one value for each of m clauses (operator meanings, write mode, execution order) |
| p | Current program, a finite statement sequence |
| a ∈ A(p) | Intervention: one structured edit, giving program a(p) |
| g | Objective: target variable and goal value |
| C | Constraints: predicates over trajectories |
| H | Horizon: number of statements executed |
| T_r | Deterministic small-step transition function under r |

**Oracle.** O(s, r, a) = (s_1, …, s_H), from executing a(p) from s under T_r. Two independent interpreters must agree. Invalid edits return ⊥ with a reason and never a state.

**Utility.** U(s, r, a; g) = −|s_H[target] − goal|, with constraint violations reported separately. Ties are kept and labelled.

**Predictor.** p_θ(s_{1:H} | s, r, a). It never sees oracle output for the query before it commits.

**Decision.** â = argmax over a in a fixed candidate set of the utility of the predicted consequence. Regret = max_a U − U(â).

## Two kinds of counterfactual

- **Intervention counterfactual:** same (s, r), different a.
- **Rule counterfactual:** same (s, a), different r.

Both are obtained by execution from a restored state. Dynamics are deterministic and fully specified, so nothing has to be inferred about hidden noise. These are interventional contrasts, not Pearl-style counterfactuals, and the paper must say so.

## Reversal quads

A quad (s, a_1, a_2, r_1, r_2) has r_1 and r_2 differing in exactly one clause. Define the preference gap

D(r) = U(s, r, a_1) − U(s, r, a_2).

It is a **strict reversal** if D(r_1) · D(r_2) < 0. A predictor is **both-correct** if it orders a_1 and a_2 correctly under both rule systems.

**Proposition 1.** If a scorer has the form q(s, r, a) = f(s, a) + h(s, r), then it is both-correct on no strict reversal.
*Proof.* Its gap is q(s, r, a_1) − q(s, r, a_2) = f(s, a_1) − f(s, a_2), which does not depend on r. A gap with the same sign under both rules matches the true sign under at most one. ∎

Rule-blind scorers are the case h = 0. The converse is false: a rule–intervention interaction is necessary, not sufficient.

**Reference levels for both-correct:** additive or rule-blind 0%, independent coin flips 25%, oracle 100%. A score under 25% therefore signals systematic rule neglect, not noise.

## Splits

| Split | Definition |
|---|---|
| IID | Seen rule systems, new states and programs |
| Composition | Each clause value seen in training, this combination never seen |
| Primitive | An operator meaning never seen, given by its definition table |
| Structure | Edit and statement patterns never seen together |
| Horizon | Longer programs than in training |
| Partial | One clause hidden and marked as hidden |
| Ambiguous | Two clauses conflict; correct output is "underspecified" |

For a quad, **both** rule systems must come from the held-out side. States, programs and rule systems are hashed, and tests fail on any overlap that a split forbids.

## Partial information

If a clause is hidden, the consistent rule systems form a set R(o). The consequence is **identified** only if every r ∈ R(o) gives the same result. Otherwise the correct output is the set of outcomes, or abstention. No method can recover the true outcome from the input in that case, and scoring must not reward a lucky guess.

**Uncertainty** means calibrated probability of being wrong, measured on held-out outcomes, both for all candidates and for the candidate the planner selected. The second is the one that matters for decisions.

## Terms kept separate

| Term | Meaning here |
|---|---|
| Prediction | Estimating a consequence without executing it |
| Verification | Executing the oracle; always overrides a prediction |
| Causal identification | Whether the available information determines the answer |
| Planning | Choosing an intervention using predictions |
| Discovery | Inferring unknown rules. Out of scope |
