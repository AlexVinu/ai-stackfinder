"""Offline evaluation only. Never read an owner's examples or change the search policy."""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

START = time.perf_counter()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ai_stackfinder.catalog import open_catalog
from ai_stackfinder.planner import Requirements, assess
from ai_stackfinder.semantic import configure, passage
from scripts.benchmarks.promotion import decision
from scripts.benchmarks.tasks import EXACT, TASKS, cases, metrics, position, snapshot

PROTOCOL = ROOT / "data/evaluation/task-rank-protocol.json"


class PairRanker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(width * 2 + 1, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, q, docs):
        product = q * docs
        cosine = product.sum(dim=-1, keepdim=True)
        return self.score(torch.cat((product * 100, abs(q - docs) * 10, cosine), dim=-1)).squeeze(
            -1
        )


class DualEncoder(nn.Module):
    """Fit separate residual query and document projections above frozen E5."""

    def __init__(self, width):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, width))
        self.doc = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, width))

    def project_query(self, x):
        return F.normalize(x + 0.05 * self.query(x))

    def project_docs(self, x):
        return F.normalize(x + 0.05 * self.doc(x))

    def forward(self, q, docs):
        return 40 * (self.project_query(q) * self.project_docs(docs)).sum(dim=-1)


class CrossEncoder(nn.Module):
    """The pretrained transformer has already attended over both texts in one sequence."""

    def __init__(self, width):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, q, joint):
        return self.score(joint * 10).squeeze(-1)


MODELS = {"pair": PairRanker, "dual": DualEncoder, "cross": CrossEncoder}


def verify(protocol, tasks):
    if (
        hashlib.sha256(TASKS.read_bytes()).hexdigest() != protocol["tasks"]
        or snapshot(ROOT) != protocol["snapshot"]
    ):
        raise ValueError("Frozen snapshot changed")
    owners = {}
    for task in tasks:
        for key in [task["project"], *task["names"], *task["queries"]]:
            if owners.setdefault(key.casefold(), task["split"]) != task["split"]:
                raise ValueError("Project, query or product shared between splits")
    for pos, neg in protocol["contrasts"].items():
        if any(owners[name.casefold()] != "train" for name in [pos, *neg]):
            raise ValueError("Non-training label in contrasts")


class Run:
    def __init__(self, catalog, protocol, architecture):
        self.architecture = architecture
        self.catalog = catalog
        self.protocol = protocol
        self.encoder = catalog.encoder
        if not self.encoder or self.encoder.revision != protocol["model"]:
            raise ValueError("Local E5 revision mismatch")
        keys, matrix, _ = self.encoder.indexed
        self.matrix = torch.from_numpy(matrix)
        self.index = {key: i for i, key in enumerate(keys)}
        self.names = {}
        for key in keys:
            self.names.setdefault(catalog.cards[key]["name"].casefold(), []).append(key)

    def query(self, text):
        return torch.from_numpy(
            self.encoder.model.encode(
                ["query: " + text], normalize_embeddings=True, show_progress_bar=False
            )
        )

    def features(self, query, ids):
        if self.architecture == "cross":
            texts = ["query: " + query + "\n" + passage(self.catalog.cards[k]) for k in ids]
            return torch.from_numpy(
                self.encoder.model.encode(
                    texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
                )
            )
        return self.matrix[[self.index[key] for key in ids]]

    def pairs(self, tasks):
        pairs = []
        for task in tasks:
            if task["split"] != "train":
                continue
            targets = task["names"]
            negatives = self.protocol["contrasts"][targets[0]]
            pos = [k for name in targets for k in self.names[name.casefold()]]
            neg = [k for name in negatives for k in self.names[name.casefold()]]
            for query in task["queries"]:
                q = self.query(query)
                vectors = self.features(query, pos + neg)
                for target in vectors[: len(pos)]:
                    for other in vectors[len(pos) :]:
                        pairs.append((q[0], target, other))
        return [torch.stack(tensors) for tensors in zip(*pairs, strict=True)]

    @torch.no_grad()
    def recall(self, model, test):
        """Compare full-index retrieval before and after projection, without changing filters."""
        keys = self.encoder.indexed[0]
        matrix = model.project_docs(self.matrix)

        def order(query):
            score = matrix @ model.project_query(self.query(query))[0]
            return [keys[i] for i in torch.argsort(score, descending=True, stable=True).tolist()]

        class ProjectedIndex:
            def order(self, query):
                return order(query)

        self.catalog.encoder = ProjectedIndex()
        try:
            pools = {q: self.pool(q) for task in test for q in task["queries"]}
            return self.evaluate(test, pools, None)
        finally:
            self.catalog.encoder = self.encoder

    def pool(self, query):
        response = self.catalog.search(query, limit=self.protocol["pool"])
        if response["retrieval"]["mode"] not in ("rrf", "exact"):
            raise ValueError("Unexpected fallback")
        rows = response["results"]
        if not rows or rows[0]["match"] == "exact":
            return rows, None
        return rows, (self.query(query), self.features(query, [c["id"] for c in rows]))

    @staticmethod
    @torch.no_grad()
    def rerank(model, sample):
        rows, args = sample
        if args is None or model is None:
            return rows
        scores = model(*args)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite score")
        return [rows[i] for i in torch.argsort(scores, descending=True, stable=True).tolist()]

    @staticmethod
    def position(rows, task):
        if "positive_ids" not in task:
            return position(rows, task["names"])
        targets = set(task["positive_ids"])
        return next(
            (
                i
                for i, c in enumerate(rows, 1)
                if targets.intersection([c["id"], *(s["id"] for s in c.get("sources", []))])
            ),
            None,
        )

    def evaluate(self, tasks, pools, model):
        details = []
        for task in tasks:
            ranks = []
            for query in task["queries"]:
                ranked = self.rerank(model, pools[query])
                ranks.append(self.position(ranked, task))
            details.append({"split": task["split"], "names": task["names"], "ranks": ranks})
        report = metrics(details)["all"]
        report["in_pool"] = sum(r is not None for t in details if t["names"] for r in t["ranks"])
        report["positions"] = [t["ranks"] for t in details]
        return report

    def train(self, seed, pairs, tune, pools, *, alignment=None):
        torch.manual_seed(seed)
        model = MODELS[self.architecture](self.matrix.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        q, pos, neg = pairs
        best = None
        for epoch in range(1, max(self.protocol["epochs"]) + 1):
            optimizer.zero_grad()
            loss = F.softplus(model(q, neg) - model(q, pos)).mean()
            if alignment is not None:
                # Weak descriptions can attract their source document. They say
                # nothing about the relevance of documents in the rest of the batch.
                query, document = alignment
                loss = (
                    loss
                    + F.mse_loss(model.project_query(query), model.project_docs(document))
                    * query.shape[1]
                )
            loss.backward()
            optimizer.step()
            if epoch in self.protocol["epochs"]:
                result = self.evaluate(tune, pools, model)
                score = tuple(result[key] for key in self.protocol["selection"])
                if best is None or score > best[0]:
                    best = (
                        score,
                        epoch,
                        {key: v.detach().clone() for key, v in model.state_dict().items()},
                    )
        model.load_state_dict(best[2])
        return model.eval(), best[1]

    def constraints(self, model, pools):
        """Check the existing eligibility predicate on every returned card after ranking."""
        violations = 0
        count = 0
        for sample in pools.values():
            for card in self.rerank(model, sample):
                count += 1
                blocked, _ = assess(card, Requirements(exclude=(card["id"],)))
                hard, review = assess(card, Requirements(offline=True))
                violations += int(
                    "excluded" not in blocked
                    or (
                        not hard
                        and not review
                        and (card.get("offline") is not True or card["cost"] != "free")
                    )
                )
        return count, violations


def experiment(folder, cache, output, architecture):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    protocol = json.loads(PROTOCOL.read_text())
    tasks = cases()
    verify(protocol, tasks)
    tune = [t for t in tasks if t["split"] == "tune"]
    test = [t for t in tasks if t["split"] == "test"]
    with open_catalog() as catalog:
        configure(catalog, folder, cache)
        run = Run(catalog, protocol, architecture)
        startup = time.perf_counter() - START
        pairs = run.pairs(tasks)
        pools = {q: run.pool(q) for task in tune + test for q in task["queries"]}
        report = {
            "protocol": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
            "torch": str(torch.__version__),
            "pairs": len(pairs[0]),
            "startup_s": round(startup, 3),
            "baseline": run.evaluate(test, pools, None),
            "runs": [],
        }
        output.mkdir(parents=True, exist_ok=True)
        for seed in protocol["seeds"]:
            model, epoch = run.train(seed, pairs, tune, pools)
            state = {k: v.tolist() for k, v in model.state_dict().items()}
            payload = json.dumps(state, separators=(",", ":"), allow_nan=False).encode()
            (output / f"seed-{seed}.json").write_bytes(payload)
            exact = sum(position(run.rerank(model, run.pool(q)), [q]) == 1 for q in EXACT)
            count, violations = run.constraints(model, pools)
            result = run.evaluate(test, pools, model)
            assert result["in_pool"] == report["baseline"]["in_pool"]
            report["runs"].append(
                {
                    "seed": seed,
                    "epoch": epoch,
                    "weights_sha256": hashlib.sha256(payload).hexdigest(),
                    "exact_top1": exact,
                    "checked": count,
                    "constraint_violations": violations,
                    "test": result,
                }
            )
            if architecture == "dual":
                report["runs"][-1]["new_index"] = run.recall(model, test)
        times = []
        for task in test:
            for q in task["queries"]:
                t = time.perf_counter()
                run.rerank(model, run.pool(q))
                times.append((time.perf_counter() - t) * 1000)
        report["p95_ms"] = round(float(np.percentile(times, 95)), 3)
        report["peak_mib"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            1,
        )
        report["decision"] = decision(report)
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--architecture", choices=MODELS, default="pair")
    args = p.parse_args()
    print(json.dumps(experiment(args.model, args.cache, args.output, args.architecture), indent=2))
