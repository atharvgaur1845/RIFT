# RIFT

Does a model use the rules it is given when it chooses between interventions, or does it predict familiar-looking futures?

**Status:** the first experiment is finished and negative: crossed rule × intervention training did worse than a plain baseline (`research/RESULTS_FALSIFICATION.md`). An audit shows that the small models fail on long chains of dependent steps, not by ignoring the rules (`research/AUDIT_E1.md`). Work now moves to a diagnostic of rule reversals in pretrained LLMs, on branch `exp/llm-diagnostic`. It has no results yet.

Start with [the novelty audit](research/NOVELTY_AUDIT.md), then [the problem formulation](research/PROBLEM_FORMULATION.md), [the first experiment](research/HYPOTHESES.md) and [the execution plan](research/EXECUTION_PLAN.md).

Run the probe (standard library only):

    python3 research/probes/reversal_probe.py --length 4 --seed 0
