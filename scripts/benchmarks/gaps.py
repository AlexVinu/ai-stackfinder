"""Choose a word-coverage threshold on non-test roles and report missed and excess hints."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ai_stackfinder.catalog import open_catalog
from ai_stackfinder.guidance import coverage
from scripts.benchmarks.tasks import cases, position, snapshot

THRESHOLDS = (0.2, 0.33, 0.5, 0.67, 0.8, 1.0)


def measure(rows, threshold):
    missed = sum(not hit and support >= threshold for hit, support in rows)
    excess = sum(hit and support < threshold for hit, support in rows)
    return {
        "threshold": threshold,
        "requests": len(rows),
        "gaps": sum(not hit for hit, _ in rows),
        "missed": missed,
        "excess": excess,
    }


def run(catalog):
    samples = {"test": [], "tune": []}
    for task in cases():
        for query in task["queries"]:
            hits = catalog.search(query, limit=5)["results"]
            support = max((coverage(query, c, catalog.dictionary) for c in hits), default=0)
            samples["test" if task["split"] == "test" else "tune"].append(
                (bool(position(hits, task["names"])), support)
            )
    tune = [measure(samples["tune"], t) for t in THRESHOLDS]
    best = min(
        tune, key=lambda row: (row["missed"] + row["excess"], row["excess"], row["threshold"])
    )
    return {
        "snapshot": snapshot(ROOT),
        "tune": tune,
        "test": measure(samples["test"], best["threshold"]),
    }


if __name__ == "__main__":
    with open_catalog() as catalog:
        print(json.dumps(run(catalog), indent=2))
