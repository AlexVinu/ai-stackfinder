"""Offline bilingual recall on a frozen set of product-name targets."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import recall_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ai_stackfinder.catalog import open_catalog
from ai_stackfinder.semantic import index, load_model, retrieve


def main(args):
    examples = json.loads((ROOT / "data/evaluation/retrieval.json").read_text(encoding="utf-8"))
    model, revision = load_model(args.model)
    with open_catalog() as catalog:
        start = time.perf_counter()
        indexed = index(catalog.cards, args.cache, model, revision)
        print(
            "indexed",
            len(indexed[0]),
            "encoded",
            indexed[2],
            "seconds",
            round(time.perf_counter() - start, 2),
            flush=True,
        )
        assert index(catalog.cards, args.cache, model, revision)[2] == 0
        rows = []
        for language, query, target in examples:
            ids = [
                k for k in indexed[0] if catalog.cards[k]["name"].casefold() == target.casefold()
            ]
            if not ids:
                raise ValueError(target)
            new = all(i.startswith("verified:") for i in ids)
            start = time.perf_counter()
            results = retrieve(catalog, model, indexed, query)
            hits = {
                method: bool(set(ids) & set(ranking[:10])) for method, ranking in results.items()
            }
            rows.append((language, new, hits, (time.perf_counter() - start) * 1000))
        for group in ("ru", "en", "new", "all"):
            cases = [
                hits
                for lang, new, hits, _ in rows
                if group in (lang, "all") or (group == "new" and new)
            ]
            print(
                group,
                len(cases),
                {
                    method: round(
                        float(recall_score([1] * len(cases), [row[method] for row in cases])), 4
                    )
                    for method in results
                },
            )
        print("combined median ms", round(float(np.median([r[-1] for r in rows])), 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("cache", type=Path)
    main(p.parse_args())
