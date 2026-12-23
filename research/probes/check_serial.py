"""Leak check for the serial pilot's perfect scores. Usage: PYTHONPATH=src python research/probes/check_serial.py <results dir>

Scores saved models on programs from a seed used nowhere else, against an executor written here from the
language definition (it shares no code with rift.semantics execution), then again with the rules shuffled.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from rift.data import make_groups, rule_splits
from rift.semantics import PRIMS, family_ids
from rift.serial import logits, make

FN = {"add": lambda a, b: (a + b) % 10, "sub": lambda a, b: (a - b) % 10, "mul": lambda a, b: a * b % 10,
      "max": max, "min": min, "absdiff": lambda a, b: abs(a - b)}
N = 40_000


def execute(rule, prog, state):
    s = [int(v) for v in state]
    for dst, y, sym, z in (prog if rule[4] == 0 else prog[::-1]).tolist():
        if dst >= 0:
            v = FN[PRIMS[rule[sym]]](s[y], s[z])
            s[dst] = (s[dst] + v) % 10 if rule[3] == 1 else v
    return s


root, splits = Path(sys.argv[1]), rule_splits()
rows = lambda a: {bytes(r) for r in np.ascontiguousarray(a).astype(np.int8).reshape(len(a), -1)}
g = make_groups([77_003, 1], N, 1, 1, splits["val"])
rule, prog = g.rule[:, 0], g.prog[:, 0]
truth = np.array([execute(*x) for x in zip(rule, prog, g.state)])
swapped = rule[np.random.default_rng(0).permutation(N)]
truth_swapped = np.array([execute(*x) for x in zip(swapped, prog, g.state)])
key = lambda q: np.concatenate([q.state, q.prog[:, 0].reshape(len(q.state), -1)], 1)
rep = {"n": N, "rules_shared_train_val": len(np.intersect1d(splits["train"], splits["val"])),
       "operator_families_shared_train_val": len(np.intersect1d(family_ids(splits["train"]), family_ids(splits["val"]))),
       "executor_agrees_with_oracle": bool((truth == g.final[:, 0, 0]).all()),
       "answer_unchanged_by_shuffled_rule": float((truth == truth_swapped).all(1).mean()),
       "state_program_pairs_seen_in_training": {}, "runs": {}}
for s in (1, 2, 3):
    train = make_groups([1_000 + s, 1, 1], 2**18, 1, 1, splits["train"])
    rep["state_program_pairs_seen_in_training"][s] = len(rows(key(train)) & rows(key(g)))
    for arm in ("A1d", "A3", "A4"):
        net = make(arm).cuda().eval()
        net.load_state_dict(torch.load(root / f"{arm}-s{s}" / "model.pt", weights_only=True))
        a, b = (logits(net, g.state, r, prog).argmax(-1).cpu().numpy() for r in (rule, swapped))
        rep["runs"][f"{arm}-s{s}"] = {"acc": float((a == truth).all(1).mean()),
                                      "shuffled_rule_vs_original_answer": float((b == truth).all(1).mean()),
                                      "shuffled_rule_vs_its_own_answer": float((b == truth_swapped).all(1).mean())}
(root / "leak_check.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
