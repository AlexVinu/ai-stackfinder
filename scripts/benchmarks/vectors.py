"""Measure the exact scan cost only. No pretrained encoder or network access."""

from pathlib import Path
from time import perf_counter_ns

import numpy as np


def benchmark(n, dims):
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((n, dims), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = rng.standard_normal((103, dims), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    times = []
    for query in queries:
        start = perf_counter_ns()
        scores = vectors @ query
        ids = np.argpartition(scores, -100)[-100:]
        top = ids[np.argsort(-scores[ids])]
        times.append((perf_counter_ns() - start) / 1e6)
    np.testing.assert_array_equal(scores[top], np.sort(scores)[::-1][:100])
    print(
        "shape",
        vectors.shape,
        "MiB",
        round(vectors.nbytes / 2**20, 2),
        "median and p95 ms",
        np.percentile(times[3:], [50, 95]),
    )


if __name__ == "__main__":
    catalog = Path(__file__).resolve().parents[2] / "ai_stackfinder/resources/catalog"
    rows = 0
    for path in catalog.glob("*.jsonl"):
        with path.open("rb") as stream:
            rows += sum(1 for line in stream if line.strip())
    if rows < 100:
        raise ValueError("This benchmark requires at least 100 items")
    for dimensions in (384, 1024):
        benchmark(rows, dimensions)
