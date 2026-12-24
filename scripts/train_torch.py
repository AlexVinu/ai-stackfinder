"""Train the historical pairwise ranker on CPU and export portable artifacts."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import train as ref


def torch_epochs(pairs, rng):
    n = len(ref.FEATURES)
    net = torch.nn.Sequential(
        torch.nn.Linear(n, 12), torch.nn.Tanh(), torch.nn.Linear(12, 1, bias=False)
    ).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.from_numpy(rng.normal(0, 0.35, (n, 12)).T))
        net[0].bias.zero_()
        net[2].weight.copy_(torch.from_numpy(rng.normal(0, 0.1, (1, 12))))
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-4, foreach=False)
    for epoch in range(1, 31):
        ids = rng.permutation(len(pairs))
        for start in range(0, len(ids), 256):
            scores = net(torch.from_numpy(pairs[ids[start : start + 256]])).squeeze(-1)
            loss = torch.nn.functional.softplus(scores[:, 1] - scores[:, 0]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (1, 3, 5, 10, 15, 20, 25, 30):
            yield (
                epoch,
                ref.serialize(
                    net[0].weight.detach().numpy().T,
                    net[0].bias.detach().numpy(),
                    net[2].weight.detach().numpy().ravel(),
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = ref.benchmark(torch_epochs)
    ref.save(args.out, *result)
    print(json.dumps(result[0], indent=2))
