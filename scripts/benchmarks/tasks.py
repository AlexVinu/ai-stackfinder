"""Frozen task-level retrieval checks. Can run against a checkout of 1.0 via --root."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "data/evaluation/tasks.jsonl"
EXACT = [
    "iroh",
    "libp2p",
    "GossipSub",
    "Git",
    "Tkinter",
    "PySide6",
    "keyring",
    "cryptography",
    "llama-cpp-python",
    "PyArrow",
    "FastMCP",
    "llama.cpp",
    "C",
    "C++",
    "C#",
]


def cases():
    return [json.loads(row) for row in TASKS.read_text().splitlines()]


def snapshot(root):
    digest = hashlib.sha256()
    folder = root / "ai_stackfinder/resources"
    for path in sorted([*folder.glob("catalog/*.jsonl"), *folder.glob("*.json")]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def position(rows, names):
    targets = {n.casefold() for n in names}
    return next((i for i, c in enumerate(rows, 1) if c["name"].casefold() in targets), None)


def metrics(details):
    report = {}
    for split in ["train", "dev", "tune", "test", "all"]:
        tasks = [item for item in details if item["names"] and split in (item["split"], "all")]
        ranks = [i for item in tasks for i in item["ranks"]]
        report[split] = {
            "tasks": len(tasks),
            "first5": sum((t["ranks"][0] or 11) <= 5 for t in tasks),
            "queries": len(ranks),
        }
        for k in (5, 10):
            report[split][f"hit{k}"] = sum((i or 11) <= k for i in ranks)
            report[split][f"robust{k}"] = sum(
                all((i or 11) <= k for i in t["ranks"]) for t in tasks
            )
    return report


def evaluate(search):
    details = []
    for item in cases():
        rows = [search(q) for q in item["queries"]]
        details.append(
            {
                "split": item["split"],
                "names": item["names"],
                "ranks": [position(r, item["names"]) for r in rows],
                "empty": sum(not r for r in rows),
            }
        )
    exact = {q: position(search(q), [q]) for q in EXACT}
    return {"metrics": metrics(details), "exact": exact, "tasks": details}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--terms", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.root.resolve()))
    from ai_stackfinder.catalog import open_catalog

    with open_catalog() as catalog:
        report = evaluate(lambda q: catalog.search(q, limit=10, terms=args.terms)["results"])
        report.update(
            snapshot=snapshot(args.root),
            queries=hashlib.sha256(TASKS.read_bytes()).hexdigest(),
            cards=len(catalog.cards),
            terms=args.terms,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
