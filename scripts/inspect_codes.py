"""What each code of a trained `commit` network stands for (research/BELIEF_EXPERIMENT.md).

agree[z, k]: mean probability code z gives to the result operator k would produce, over all operands, old values and write modes.
used[k, z]:  mean probability that four examples of operator k select code z.
Two operators that select the same code, which agrees with each of them only in part, share that code.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rift import uncertain as U
from rift.belief import M, Net


@torch.no_grad()
def inspect(net: Net, n: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    p = net.table().exp()  # (codes, 2, a, b, old, new)
    w, a, b, old = torch.meshgrid(torch.arange(2), *(torch.arange(M),) * 3, indexing="ij")
    ops = torch.as_tensor(U.TABLE, dtype=torch.long)
    agree = torch.stack([p[:, w, a, b, old, (ops[k][a, b] + w * old) % M].mean((1, 2, 3, 4)) for k in range(U.K)], 1)
    ab = torch.randint(0, M, (n, U.MAX_EX, 2), generator=torch.Generator().manual_seed(0))
    used = torch.stack([net.codes(torch.cat([ab, ops[k][ab[..., 0], ab[..., 1]][..., None]], -1)).exp().mean(0) for k in range(U.K)])
    return agree.numpy(), used.numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    names, res = list(U.LIBRARY), {}
    for path in a.models:
        weights = torch.load(path, weights_only=True, map_location="cpu")
        net = Net("commit", codes=len(weights["code.weight"]))
        net.load_state_dict(weights)
        agree, used = inspect(net.eval())
        assert np.allclose(used.sum(1), 1, atol=1e-4)
        print(f"\n{path.parent.name}: codes picked at least 5% of the time by some operator: {(used.max(0) > .05).sum()} of {net.n_codes}")
        for k, name in enumerate(names):
            z = int(used[k].argmax())
            others = [names[j] for j in range(U.K) if j != k and used[j, z] > .5]
            print(f"  {name:12} code {z:2} picked {used[k, z]:.2f}  agrees {agree[z, k]:.2f}  expected {used[k] @ agree[:, k]:.2f}  shared with {others}")
        res[path.parent.name] = {"operators": names, "agree": agree.round(4).tolist(), "used": used.round(4).tolist()}
    a.out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
