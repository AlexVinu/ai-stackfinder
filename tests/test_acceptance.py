import gzip
import hashlib
import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from ai_stackfinder.assessment import assessment
from ai_stackfinder.catalog import open_catalog
from scripts.benchmarks import acceptance, domain_rank, performance
from scripts.benchmarks.companion import rows

EVAL = acceptance.TASKS.parent


def test_replay_acceptance():
    result = acceptance.run()
    assert result == json.loads((EVAL / "acceptance.json").read_text())
    assert result["passed"] and all(result["cycle"].values())
    assert result["constraints"]["failures"] == []
    assert result["test"]["hit5"] == result["current_test"]["hit5"]
    gap = json.loads((EVAL / "gaps.json").read_text())["test"]
    assert all(result["test"][k] == gap[k] for k in ("requests", "gaps", "missed", "excess"))
    for split in ("all", "test"):
        data = result[split]
        assert (
            data["automatic"] + data["owner_required"] + data["no_selection_or_review"]
            == data["requests"]
        )
        assert data["filtered_wrong_type"] == 0
        assert data["wrong_first_type"] == 0
        assert data["hint_disagreements"] == 0


def test_resolution_and_requirements_shared_with_planning():
    spec = {"query": "SQLite", "needs": ["unverified-feature"]}
    with open_catalog() as catalog:
        hint = catalog.search(**spec)["external_search"]
        assert hint["action"] == "verify_candidate" and not hint["permission_granted"]
        role = assessment(catalog, {"db": spec})["roles"]["db"]
        assert role["external_search"] == hint and not role["selected"]
        assert "feature_unknown:unverified-feature" in role["owner_review"][0]["reasons"]
        handled = spec | {"resolution": {"token": hint["token"], "outcome": "unverified"}}
        after = assessment(catalog, {"db": handled})["roles"]["db"]
        assert after["owner_review"] == role["owner_review"]
        assert after["external_search"]["action"] == "stop"


def test_reject_incomparable_measurements():
    trial = {
        "queries": "one",
        "runtime": ["python"],
        "quality": {"cases": 2, "correct": 2},
        "startup_s": 1.0,
        "p95_ms": 1,
        "median_ms": 1,
        "peak_mib": 10,
        "version": "1",
    }
    runs = [
        dict(trial, method=method)
        for method in performance.VALIDATORS
        for _ in range(performance.ROUNDS)
    ]
    assert len(performance.summarize(runs, performance.VALIDATORS)["results"]) == 2
    for changes in (
        {"queries": "other"},
        {"runtime": ["another"]},
        {"version": "2"},
        {"quality": {"cases": 2, "correct": 1}},
        {"encoded": 1},
    ):
        with pytest.raises(ValueError):
            performance.summarize([*runs[:-1], runs[-1] | changes], performance.VALIDATORS)
    with pytest.raises(ValueError):
        performance.summarize(runs[:-1], performance.VALIDATORS)


@pytest.mark.parametrize("method", performance.VALIDATORS)
def test_candidate_output(method):
    pytest.importorskip(method)
    validate = performance.validator(method)
    assert all(validate(job) == expected for job, expected in performance.workload())


def test_companion_integrity_and_split(tmp_path):
    payload = b'{"value":1}\n'
    archive = tmp_path / "input.jsonl.gz"
    archive.write_bytes(gzip.compress(payload))
    assert rows(archive, hashlib.sha256(payload).hexdigest()) == [{"value": 1}]
    with pytest.raises(ValueError):
        rows(archive, hashlib.sha256(archive.read_bytes()).hexdigest())
    cards = {"x": {"source": "a"}, "y": {"source": "b"}}
    item = {
        "split": "test",
        "candidate_ids": ["x", "y"],
        "positive_ids": ["y"],
        "dataset": "summaries",
        "lang": "ru",
    }
    samples, skipped = domain_rank.select(cards, [item, item | {"lang": "en"}], {})
    assert samples == [item] and skipped == 1
    with pytest.raises(ValueError):
        domain_rank.select(cards, [item, item | {"split": "train"}], {})
    with pytest.raises(ValueError):
        domain_rank.select(cards, [item | {"positive_ids": ["missing"]}], {})


def test_shortlists_and_reference_retrieval():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, body)")
        db.executemany("INSERT INTO docs VALUES (?,?)", [("a", "apple"), ("b", "pear")])
        task = {"query": "new", "candidate_ids": ["a", "b"], "positive_ids": ["b"]}
        ranks, empty = domain_rank.positions(db, task, {"a": 0.0, "b": 1.0})
        assert empty and ranks == {"given": 2, "bm25": 2, "e5": 1, "rrf": 1}
        stats = domain_rank.reference(
            db,
            ["a", "b"],
            np.eye(2),
            {"new": np.array([0, 1])},
            [{"queries": ["new"], "positive_ids": ["b"]}],
        )
        assert stats["bm25"]["hit5"] == 0 and stats["rrf"]["hit5"] == 1
