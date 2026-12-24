"""One process per method. Frozen inputs, startup, hot query latency and peak RSS."""

import argparse
import hashlib
import json
import platform
import resource
import sqlite3
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.benchmarks.tasks import TASKS, evaluate, snapshot


def run(method, folder, cache):
    start = time.perf_counter()
    from ai_stackfinder.catalog import open_catalog
    from ai_stackfinder.retrieval import grouped
    from ai_stackfinder.semantic import configure

    with open_catalog() as catalog:
        if method in {"rrf", "e5"}:
            configure(catalog, folder, cache)
            if not catalog.encoder:
                raise RuntimeError("No local encoder. Refusing to measure fallback as E5")
        startup = time.perf_counter() - start

        def search(q):
            if method == "e5":
                rows = ((catalog.cards[key], "e5") for key in catalog.encoder.order(q)[:100])
                return [card for card, _ in grouped(rows)][:10]
            return catalog.search(q, terms=method == "bm25")["results"]

        search("warm up search")
        times = []

        def timed(q):
            before = time.perf_counter()
            hits = search(q)
            times.append((time.perf_counter() - before) * 1000)
            return hits

        result = evaluate(timed)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result.update(
            method=method,
            startup_s=round(startup, 4),
            median_ms=round(statistics.median(times), 3),
            p95_ms=round(sorted(times)[int(len(times) * 0.95)], 3),
            peak_mib=round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1),
            runtime=[
                platform.system(),
                platform.release(),
                platform.machine(),
                platform.python_version(),
                sqlite3.sqlite_version,
            ],
            queries=hashlib.sha256(TASKS.read_bytes()).hexdigest(),
            snapshot=snapshot(ROOT),
            exact_top1=sum(rank == 1 for rank in result["exact"].values()),
            empty_controls=sum(item["empty"] for item in result["tasks"] if not item["names"]),
        )
        if catalog.encoder:
            result.update(
                model=catalog.encoder.revision,
                encoded=catalog.encoder.indexed[2],
                versions={
                    k: version(k)
                    for k in ["numpy", "torch", "sentence-transformers", "transformers"]
                },
            )
        result["positions"] = [row["ranks"] for row in result.pop("tasks")]
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("p0", "bm25", "e5", "rrf"))
    p.add_argument("--model", type=Path)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.method, args.model, args.cache), indent=2, ensure_ascii=False))
