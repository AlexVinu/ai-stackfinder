"""Optional domains-v3 evaluation. Keep fixed shortlists and reference retrieval separate."""

import argparse
import json
import re
import sqlite3
import sys
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai_stackfinder.semantic import fuse, load_model
from scripts.benchmarks.companion import rows


def select(cards, tasks, splits):
    samples = []
    skipped = 0
    for t in tasks:
        candidates = t["candidate_ids"]
        if (
            len(set(candidates)) != len(candidates)
            or len(t["positive_ids"]) != 1
            or t["positive_ids"][0] not in candidates
            or len(candidates) < 2
        ):
            raise ValueError("Invalid shortlist")
        for key in candidates:
            source = cards[key]["source"]
            if splits.setdefault(source, t["split"]) != t["split"]:
                raise ValueError("Source package repeated across splits")
        if t["split"] != "test":
            continue
        if t["dataset"] == "summaries" and t["lang"] == "en":
            skipped += 1
        elif (t["dataset"], t["lang"]) in {("keywords", "en"), ("summaries", "ru")}:
            samples.append(t)
        else:
            raise ValueError("Unknown evaluation task")
    return samples, skipped


def reference(db, keys, matrix, queries, group):
    import numpy as np

    counts = {
        method: {"first": 0, "hit5": 0, "hit20": 0, "ids_at5": 0}
        for method in ("bm25", "e5", "rrf")
    }
    for row in group:
        query = row["queries"][0]
        terms = " OR ".join(f'"{w}"' for w in re.findall(r"\w+", query))
        sql = "SELECT id FROM docs WHERE docs MATCH ? ORDER BY bm25(docs),id LIMIT 100"
        words = [k for (k,) in db.execute(sql, (terms,))] if terms else []
        dense = [keys[i] for i in np.argsort(-(matrix @ queries[query]), kind="stable")[:100]]
        target = set(row["positive_ids"])
        for method, order in [("bm25", words), ("e5", dense), ("rrf", fuse(words, dense))]:
            stats = counts[method]
            stats["first"] += bool(target.intersection(order[:1]))
            stats["hit5"] += bool(target.intersection(order[:5]))
            stats["hit20"] += bool(target.intersection(order[:20]))
            stats["ids_at5"] += len(target.intersection(order[:5]))
    return {
        "queries": len(group),
        "target_ids": sum(len(r["positive_ids"]) for r in group),
        **counts,
    }


def positions(db, task, scores):
    # Break lexical ties, including no matches, in the supplied shuffled order.
    keys = task["candidate_ids"]
    target = task["positive_ids"][0]
    terms = " OR ".join(f'"{w}"' for w in re.findall(r"\w+", task["query"]))
    placeholders = ",".join("?" for _ in keys)
    sql = f"SELECT id,bm25(docs) FROM docs WHERE docs MATCH ? AND id IN ({placeholders})"
    weights = dict(db.execute(sql, (terms, *keys))) if terms else {}
    words = sorted(keys, key=lambda k: weights.get(k, 0.0))
    dense = sorted(keys, key=lambda k: -scores[k])
    hybrid = fuse([k for k in words if k in weights], dense)
    orders = {"given": keys, "bm25": words, "e5": dense, "rrf": hybrid}
    return {k: v.index(target) + 1 for k, v in orders.items()}, not weights


def summarize(results):
    report = {
        "queries": len(results),
        "without_lexical_match": sum(empty for _, empty, _ in results),
        "more_than_five": sum(size > 5 for _, _, size in results),
    }
    for method in ("given", "bm25", "e5", "rrf"):
        ranks = [(pos[method], size) for pos, _, size in results]
        report[method] = {
            "first": sum(rank == 1 for rank, _ in ranks),
            "hit5": sum(rank <= 5 for rank, _ in ranks),
            "hit5_long": sum(rank <= 5 and size > 5 for rank, size in ranks),
            "mrr": round(sum(1 / rank for rank, _ in ranks) / len(ranks), 4),
        }
    return report


def run(folder, model_dir):
    import numpy as np
    import torch

    torch.set_num_threads(2)
    manifest = json.loads((folder / "manifest.json").read_text())
    digests = {
        k: manifest["sets"][k]["sha256"] for k in ("cards", "ranking", "keywords", "summaries")
    }
    cards = {c["package"]: c for c in rows(folder / "cards.jsonl.gz", digests["cards"])}
    splits = {}
    tasks, skipped = select(cards, rows(folder / "ranking.jsonl.gz", digests["ranking"]), splits)
    groups = {"keywords_en": [], "summaries_ru": []}
    full = {k: [] for k in groups}
    for dataset, lang in [("keywords", "en"), ("summaries", "ru")]:
        for row in rows(folder / f"{dataset}.jsonl.gz", digests[dataset]):
            for key in row["positive_ids"]:
                source = cards[key]["source"]
                if splits.setdefault(source, row["split"]) != row["split"]:
                    raise ValueError("Source package repeated across splits")
            if row["split"] == "test" and row["lang"] == lang:
                full[dataset + "_" + lang].append(row)
    docs = {key: key + " " + card["summary"] for key, card in cards.items()}
    keys = sorted(docs)
    model, revision = load_model(model_dir)

    def encode(strings):
        values = model.encode(
            strings, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        if not np.isfinite(values).all():
            raise ValueError("Invalid embeddings")
        return values

    matrix = encode(["passage: " + docs[k] for k in keys])
    vectors = dict(zip(keys, matrix, strict=True))
    phrases = sorted(
        {t["query"] for t in tasks} | {r["queries"][0] for group in full.values() for r in group}
    )
    queries = dict(zip(phrases, encode(["query: " + q for q in phrases]), strict=True))
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, body)")
        db.executemany("INSERT INTO docs VALUES (?,?)", docs.items())
        performance = {
            key: reference(db, keys, matrix, queries, group) for key, group in full.items()
        }
        for task in tasks:
            q = queries[task["query"]]
            scores = {key: float(vectors[key] @ q) for key in task["candidate_ids"]}
            ranks, empty = positions(db, task, scores)
            groups[task["dataset"] + "_" + task["lang"]].append((ranks, empty, len(scores)))
    return {
        "data": digests,
        "model": revision,
        "excluded_english_summaries": skipped,
        "versions": {
            "sqlite": sqlite3.sqlite_version,
            **{k: version(k) for k in ("numpy", "torch", "sentence-transformers", "transformers")},
        },
        "shortlists": {key: summarize(group) for key, group in groups.items()},
        "documents": len(docs),
        "reference": performance,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--data", type=Path, default=ROOT / "data/training/domains-v3")
    args = p.parse_args()
    print(json.dumps(run(args.data, args.model), indent=2))
