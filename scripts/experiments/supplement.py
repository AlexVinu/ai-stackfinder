"""Independent, optional replay on the companion retrieval-v1 and stack-v2 data."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.benchmarks.companion import rows
from scripts.experiments.task_rank import (
    PROTOCOL,
    Run,
    cases,
    configure,
    open_catalog,
    torch,
    verify,
)


def inputs(data, protocol):
    first = data / "evaluation/retrieval-v1"
    second = data / "training/stack-v2"
    v1 = json.loads((first / "manifest.json").read_text())
    v2 = json.loads((second / "manifest.json").read_text())
    if not protocol["snapshot"] == v1["snapshot"] == v2["catalog"]:
        raise ValueError("Catalog mismatch")
    tasks = rows(first / "tasks.jsonl", v1["tasks"])
    providers = rows(second / "model_provider.jsonl.gz", v2["sets"]["model_provider"]["sha256"])
    projects = {}
    variants = {}
    for task in tasks + providers:
        split = task["split"]
        if "project" in task and projects.setdefault(task["project"], split) != split:
            raise ValueError("Project split changed")
        if set(task["positive_ids"]) & set(task["negative_ids"]):
            raise ValueError("Conflicting labels")
        for key in task["positive_ids"] + task["negative_ids"]:
            if variants.setdefault(key, split) != split:
                raise ValueError("Variant repeated across splits")
    return (
        tasks,
        providers,
        {"tasks": v1["tasks"], "providers": v2["sets"]["model_provider"]["sha256"]},
    )


def tensors(run, tasks, split):
    """One explicit, active hard negative per positive query. No in-batch negatives."""
    triplets = []
    for t in tasks:
        if t["split"] != split:
            continue
        pos = [run.index[k] for k in t["positive_ids"] if k in run.index]
        neg = [run.index[k] for k in t["negative_ids"] if k in run.index]
        if pos and neg:
            for i, query in enumerate(t["queries"]):
                triplets.append((query, pos[i % len(pos)], neg[i % len(neg)]))
    queries, positives, negatives = zip(*triplets, strict=True)
    embeddings = run.encoder.model.encode(
        ["query: " + q for q in queries],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )
    return torch.from_numpy(embeddings), run.matrix[list(positives)], run.matrix[list(negatives)]


def combine(general, structured):
    # Balance domains. Cycle all small-domain examples without introducing new labels.
    indices = torch.arange(len(structured[0])) % len(general[0])
    return tuple(torch.cat([a[indices], b]) for a, b in zip(general, structured, strict=True))


@torch.no_grad()
def accuracy(model, triples):
    q, pos, neg = triples
    if model is None:
        margin = (q * (pos - neg)).sum(dim=1)
    else:
        margin = model(q, pos) - model(q, neg)
    return {"pairs": len(q), "correct": int((margin > 0).sum()), "ties": int((margin == 0).sum())}


def alignments(data, run, tasks, manifest):
    v1 = json.loads((data / "evaluation/retrieval-v1/manifest.json").read_text())
    v2 = json.loads((data / "training/stack-v2/manifest.json").read_text())
    manifest.update(weak=v1["training"], descriptions=v2["sets"]["descriptions"]["sha256"])
    weak = rows(data / "training/retrieval-v1.jsonl.gz", manifest["weak"])
    desc = rows(data / "training/stack-v2/descriptions.jsonl.gz", manifest["descriptions"])
    candidates = [(r["query"], r["positive_ids"][0]) for r in weak if r["source"] == "dev_summary"]
    candidates.extend(
        (r["queries"][0], r["positive_ids"][0]) for r in desc if r["split"] == "train"
    )
    protected = {
        k for t in tasks if t["split"] != "train" for k in t["positive_ids"] + t["negative_ids"]
    }

    def identifiers(key):
        card = run.catalog.cards[key]
        return {key, card["name"].casefold(), card.get("repo", "").casefold().rstrip("/")} - {""}

    reserved = set().union(*(identifiers(key) for key in protected))
    clean = [
        (q, k)
        for q, k in candidates
        if k in run.index and identifiers(k).isdisjoint(reserved) and len(q) <= 160
    ]
    vectors = run.encoder.model.encode(
        ["query: " + q for q, k in clean],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )
    return torch.from_numpy(vectors), run.matrix[[run.index[k] for q, k in clean]]


def trial(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    protocol = json.loads(PROTOCOL.read_text())
    verify(protocol, cases())
    tasks, providers, manifest = inputs(args.data, protocol)
    tune = [t for t in tasks if t["split"] == "tune"]
    test = [t for t in tasks if t["split"] == "test"]
    with open_catalog() as catalog:
        configure(catalog, args.model, args.cache)
        run = Run(catalog, protocol, "pair")
        # These targets are disjoint from the initial ranking protocol.
        seen = {n.casefold() for t in cases() for n in t["names"]}
        if any(
            catalog.cards[k]["name"].casefold() in seen
            for t in tasks
            for k in t["positive_ids"] + t["negative_ids"]
        ):
            raise ValueError("Target reused across benchmarks")
        pools = {q: run.pool(q) for t in tune + test for q in t["queries"]}
        catalog.encoder = None
        try:
            lexical = {q: (catalog.search(q, limit=20)["results"], None) for q in pools}
        finally:
            catalog.encoder = run.encoder
        training = tensors(run, tasks, "train")
        provider_training = tensors(run, providers, "train")
        check = tensors(run, providers, "test")
        report = {
            "data": manifest,
            "snapshot": protocol["snapshot"],
            "model": protocol["model"],
            "versions": {
                k: version(k) for k in ("numpy", "torch", "sentence-transformers", "transformers")
            },
            "training": {"tasks": len(training[0]), "providers": len(provider_training[0])},
            "p0": run.evaluate(test, lexical, None),
            "rrf": run.evaluate(test, pools, None),
            "provider_cosine": accuracy(None, check),
            "runs": [],
        }
        for label, samples in [("v1", training), ("v1+v2", combine(training, provider_training))]:
            for seed in protocol["seeds"]:
                model, epoch = run.train(seed, samples, tune, pools)
                count, violations = run.constraints(model, pools)
                report["runs"].append(
                    {
                        "data": label,
                        "seed": seed,
                        "epoch": epoch,
                        "checked": count,
                        "violations": violations,
                        "test": run.evaluate(test, pools, model),
                        "provider": accuracy(model, check),
                    }
                )
        run.architecture = "dual"
        alignment = alignments(args.data, run, tasks, manifest)
        report["training"]["descriptions"] = len(alignment[0])
        report["retrieval"] = []
        for seed in protocol["seeds"]:
            model, epoch = run.train(seed, training, tune, pools, alignment=alignment)
            report["retrieval"].append(
                {"seed": seed, "epoch": epoch, "new_index": run.recall(model, test)}
            )
        # Keep individual query ranks local. Publish only aggregate quality and checksums.
        for metrics in [
            report["p0"],
            report["rrf"],
            *(r["test"] for r in report["runs"]),
            *(r["new_index"] for r in report["retrieval"]),
        ]:
            del metrics["positions"]
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    print(json.dumps(trial(parser.parse_args()), indent=2))
