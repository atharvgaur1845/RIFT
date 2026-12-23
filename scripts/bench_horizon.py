"""Seconds per training step on this machine, as used by rift.horizon."""
import os
import time

import torch

from rift.data import make_groups, rule_splits
from rift.horizon import TRAIN_LENGTHS, Net, autocast, loss_fn
from rift.serial import trace

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = {}
for n in TRAIN_LENGTHS:
    g = make_groups([1, n], 1024, 1, 1, rule_splits()["train"], n)
    data[n] = [torch.from_numpy(x).long().to(dev) for x in (g.state, g.rule[:, 0], g.prog[:, 0], trace(g.rule[:, 0], g.prog[:, 0], g.state)[0])]
total = {}
for fp32 in ("0", "1"):
    os.environ["RIFT_FP32"] = fp32
    for tied in (True, False):
        net = Net(tied).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-4)
        for rep in range(2):  # the first round warms up
            t = time.time()
            for n in TRAIN_LENGTHS:
                with autocast(dev):
                    loss = loss_fn(net, True, *data[n])
                opt.zero_grad(); loss.backward(); opt.step()
            loss.item()
        total[fp32] = total.get(fp32, 0) + time.time() - t
        print(f"threads {torch.get_num_threads()} fp32={fp32} tied={tied} {(time.time() - t) / len(data):.3f} s/step", flush=True)
print("FP32", min(total, key=total.get))
