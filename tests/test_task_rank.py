import hashlib
import json

import pytest

from scripts.benchmarks.promotion import EVAL, decision
from scripts.benchmarks.tasks import EXACT, TASKS, cases, metrics


def test_protocol_and_trials():
    protocol = EVAL / "task-rank-protocol.json"
    rules = json.loads(protocol.read_text())
    assert rules["tasks"] == hashlib.sha256(TASKS.read_bytes()).hexdigest()
    projects, products = {}, {}
    for t in cases():
        assert projects.setdefault(t["project"], t["split"]) == t["split"]
        for name in t["names"]:
            assert products.setdefault(name.casefold(), t["split"]) == t["split"]
    for name, negatives in rules["contrasts"].items():
        assert name not in negatives
        assert all(products[n.casefold()] == "train" for n in [name, *negatives])
    report = json.loads((EVAL / "task-rank.json").read_text())
    assert report["protocol"] == hashlib.sha256(protocol.read_bytes()).hexdigest()
    assert report["decision"] == decision(report)
    assert not report["decision"]["eligible"]
    tests = [t for t in cases() if t["split"] == "test"]
    for trial in report["runs"]:
        assert trial["constraint_violations"] == 0 and trial["exact_top1"] == len(EXACT)
        scores = trial["test"]
        assert scores["in_pool"] == report["baseline"]["in_pool"]
        measured = metrics(
            [dict(t, ranks=r) for t, r in zip(tests, scores["positions"], strict=True)]
        )["test"]
        assert all(scores[k] == value for k, value in measured.items())
    report["runs"].pop()
    with pytest.raises(ValueError):
        decision(report)


def test_promotion_requires_every_seed_and_budget():
    r = json.loads((EVAL / "task-rank.json").read_text())
    for trial in r["runs"]:
        trial["test"].update(robust5=10, hit5=40)
    r.update(startup_s=1, p95_ms=2, peak_mib=1000)
    assert decision(r)["eligible"]
    for key in ["constraint_violations", "exact_top1"]:
        current = r["runs"][0][key]
        r["runs"][0][key] = 1
        assert not decision(r)["eligible"]
        r["runs"][0][key] = current
    r["p95_ms"] = 51
    assert not decision(r)["eligible"]


@pytest.mark.parametrize("architecture", ["dual", "cross"])
def test_alternate_architectures(architecture):
    base = json.loads((EVAL / "task-rank.json").read_text())
    r = json.loads((EVAL / f"task-rank-{architecture}.json").read_text())
    assert r["baseline"] == base["baseline"] and r["protocol"] == base["protocol"]
    assert r["decision"] == decision(r)
    assert not r["decision"]["eligible"]
    for row in r["runs"]:
        assert row["test"]["in_pool"] == r["baseline"]["in_pool"]
        assert row["constraint_violations"] == 0 and row["exact_top1"] == len(EXACT)
        for key in ["test", "new_index"] if architecture == "dual" else ["test"]:
            result = row[key]
            assert result["in_pool"] == sum(
                rank is not None for task in result["positions"] for rank in task
            )
            assert result["robust5"] == sum(
                all(rank and rank <= 5 for rank in task) for task in result["positions"]
            )
