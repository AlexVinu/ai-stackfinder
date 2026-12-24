"""Offline temporal benchmark and portable pairwise MLP training (NumPy only)."""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_stackfinder.dependencies import FEATURES, POOL, counts, predict, retrieve

SEED = 4731
CUTOFF = 2017
VALIDATION = 2018
TEST = 2019
SOURCE = ROOT / "data/training"


def records(file):
    with gzip.open(SOURCE / (file + ".jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def make_cases():
    by_year = collections.defaultdict(dict)
    for y, project, libs in records("history"):
        if y <= TEST:  # no target-year snapshot, even at inference
            by_year[y][project] = libs
    truth = collections.defaultdict(dict)
    for y, project, added in records("next"):
        truth[y][project] = set(added) - set(by_year[y][project])
    for y in sorted(truth):
        freq, graph = counts(by_year[y].values())
        popular = sorted(freq, key=lambda p: (-freq[p], p))
        queries = []
        for project, target in sorted(truth[y].items()):
            assert target
            known = set(by_year[y][project])
            candidates = retrieve(known, freq, graph, popular)
            queries.append((target, candidates))
        yield y, queries, (freq, graph)


def training_pairs(cases, rng):
    pairs = []
    for target, pool in cases:
        # Contrast positives with hard and random unobserved items from the same pool.
        negatives = [p for p in pool if p not in target]
        if not negatives:
            continue
        for pos in sorted(target.intersection(pool)):
            negative_ids = rng.choice(len(negatives), min(10, len(negatives)), replace=False)
            choices = list(dict.fromkeys(negatives[:5] + [negatives[i] for i in negative_ids]))
            pairs.extend((pool[pos], pool[neg]) for neg in choices)
    return np.array(pairs, dtype=np.float64)


def serialize(w, bias, out):
    return {
        "features": list(FEATURES),
        "snapshot": TEST,
        "hidden": w.T.tolist(),
        "bias": bias.tolist(),
        "out": out.tolist(),
    }


def train(pairs, rng):
    # Pairwise logistic loss softplus(s_negative - s_positive), tanh hidden units.
    w = rng.normal(0, 0.35, (len(FEATURES), 12))
    bias = np.zeros(12)
    out = rng.normal(0, 0.1, 12)
    params = [w, bias, out]
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    step = 0
    for epoch in range(1, 31):
        ids = rng.permutation(len(pairs))
        for start in range(0, len(pairs), 256):
            step += 1
            X = pairs[ids[start : start + 256]]
            a, b = X[:, 0], X[:, 1]
            ha, hb = np.tanh(a @ w + bias), np.tanh(b @ w + bias)
            diff = ha - hb
            g = (-1 / (1 + np.exp(np.clip(diff @ out, -40, 40)))) / len(X)
            ga = g[:, None] * out * (1 - ha * ha)
            gb = -g[:, None] * out * (1 - hb * hb)
            grads = [a.T @ ga + b.T @ gb, (ga + gb).sum(axis=0), diff.T @ g]
            for i, (p, grad) in enumerate(zip(params, grads)):
                grad += 1e-4 * p
                m[i] = 0.9 * m[i] + 0.1 * grad
                v[i] = 0.999 * v[i] + 0.001 * grad**2
                p -= 0.01 * (m[i] / (1 - 0.9**step)) / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
        if epoch in (1, 3, 5, 10, 15, 20, 25, 30):
            yield epoch, serialize(w, bias, out)


def metric_rows(cases, kind, net=None):
    rows = []
    for target, pool in cases:
        names = list(pool)
        X = np.asarray(list(pool.values()))
        if not names:
            rows.append([0.0, 0.0, 0.0])
            continue
        if kind == "popularity":
            scores = X[:, 0]
        elif kind == "cosine":
            scores = X[:, 2]
        else:
            scores = np.tanh(X @ np.array(net["hidden"]).T + net["bias"]) @ net["out"]
        ordered = sorted(zip(names, scores), key=lambda x: (-x[1], x[0]))
        hits = [i + 1 for i, (p, _) in enumerate(ordered[:10]) if p in target]
        rows.append([float(bool(hits)), len(hits) / len(target), 1 / min(hits) if hits else 0.0])
    return np.asarray(rows)


def summarize(rows):
    return dict(zip(["hit@10", "recall@10", "mrr@10"], rows.mean(axis=0).round(6).tolist()))


def benchmark(trainer=train):
    rng = np.random.default_rng(SEED)
    train_pairs = []
    train_size = 0
    for year, cases, graph in make_cases():
        if year <= CUTOFF:
            train_pairs.append(training_pairs(cases, rng))
            train_size += len(cases)
        elif year == VALIDATION:
            valid = cases
        elif year == TEST:
            test = cases
            freq, links = graph
    pairs = np.concatenate(train_pairs)
    # Choose epoch on validation MRR, never on the 2019 -> 2020 holdout.
    results = [
        (metric_rows(valid, "neural", net)[:, 2].mean(), epoch, net)
        for epoch, net in trainer(pairs, rng)
    ]
    _, epoch, net = max(results, key=lambda r: r[0])
    rows = {k: metric_rows(test, k, net) for k in ("popularity", "cosine", "neural")}
    diff = rows["neural"][:, 2] - rows["cosine"][:, 2]
    samples = np.random.default_rng(SEED).choice(diff, size=(2000, len(diff)))
    report = {
        "seed": SEED,
        "train_through": CUTOFF,
        "train_queries": train_size,
        "pair_count": len(pairs),
        "validation_year": VALIDATION,
        "validation_queries": len(valid),
        "test_year": TEST,
        "test_queries": len(test),
        "selected_epoch": epoch,
        "packages_in_snapshot": len(freq),
        "retrieval_top_cosine": POOL,
        "validation_mrr_by_epoch": {str(e): round(float(m), 6) for m, e, _ in results},
        "test": {k: summarize(r) for k, r in rows.items()},
        "test_mrr_neural_minus_cosine_bootstrap95": np.quantile(
            samples.mean(axis=1), [0.025, 0.975]
        )
        .round(6)
        .tolist(),
        "test_pool_recall_ceiling": round(
            sum(len(t.intersection(p)) / len(t) for t, p in test) / len(test), 6
        ),
    }
    # Numerical consistency between vectorized training and standard-library serving.
    examples = pairs[:64, 0, :]
    check = np.tanh(examples @ np.array(net["hidden"]).T + net["bias"]) @ net["out"]
    np.testing.assert_allclose(check, [predict(x, net) for x in examples], atol=1e-10)
    return report, net, {"frequency": freq, "links": links}


def save(out, report, model, graph):
    out.mkdir(exist_ok=True, parents=True)
    for name, data in [("benchmark", report), ("ranker", model)]:
        (out / (name + ".json")).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    with (
        (out / "graph.json.gz").open("wb") as buffer,
        gzip.GzipFile(filename="", fileobj=buffer, mode="wb", mtime=0) as f,
    ):
        f.write(json.dumps(graph, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="Directory for weights, report and graph"
    )
    args = parser.parse_args()
    result = benchmark()
    print(json.dumps(result[0], indent=2))
    save(args.out, *result)
