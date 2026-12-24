"""Compare the NumPy reference with a PyTorch port. No files are written."""

import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import train as ref
from scripts.train_torch import torch_epochs


def coverage(cases, vocabulary):
    print("test tasks", len(cases))
    for label, sets in (
        ("vocabulary", [target & vocabulary for target, _ in cases]),
        ("pool", [target.intersection(pool) for target, pool in cases]),
    ):
        recall = [len(found) / len(target) for found, (target, _) in zip(sets, cases, strict=True)]
        print(label, "macro recall", np.mean(recall), "zero hits", recall.count(0.0))


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(ref.SEED)
    parts = []
    for year, cases, graph in ref.make_cases():
        if year <= ref.CUTOFF:
            parts.append(ref.training_pairs(cases, rng))
        elif year == ref.VALIDATION:
            valid = cases
        elif year == ref.TEST:
            test = cases
            coverage(test, graph[0].keys())
    pairs = np.concatenate(parts)
    print("NumPy", np.__version__, "PyTorch CPU", torch.__version__, "pairs", pairs.shape)
    state = rng.bit_generator.state

    def run(trainer):
        gen = np.random.default_rng()
        gen.bit_generator.state = state
        start = perf_counter()
        checkpoints = list(trainer(pairs, gen))
        return perf_counter() - start, checkpoints

    for kind in ("popularity", "cosine"):
        print(kind, ref.summarize(ref.metric_rows(test, kind)))
    models = []
    for trainer in (ref.train, torch_epochs):
        _, checkpoints = run(trainer)
        times = [run(trainer)[0] for _ in range(3)]
        epoch, best = max(
            checkpoints,
            key=lambda item: (ref.metric_rows(valid, "neural", item[1])[:, 2].mean(), item[0]),
        )
        metrics = ref.summarize(ref.metric_rows(test, "neural", best))
        print(trainer.__name__, "median s", median(times), "epoch", epoch, metrics)
        models.append(best)
    for key in ("hidden", "bias", "out"):
        np.testing.assert_allclose(models[0][key], models[1][key], atol=1e-9, rtol=1e-9)


if __name__ == "__main__":
    main()
