import json
from contextlib import closing
from datetime import date

import pytest

from ai_stackfinder.brief import interpret, propose
from ai_stackfinder.catalog import Catalog
from ai_stackfinder.planner import Requirements, plan
from ai_stackfinder.stacks import validate_selection
from ai_stackfinder.validation import validated


def row(key, name="lib", **kwargs):
    return validated(
        [
            {
                "name": name,
                "id": "private:" + key,
                "kind": "library",
                "summary": "a library",
                "areas": ["developer"],
                "cost": "free",
                "evidence": {
                    "source": "https://example.org/",
                    "checked": date.today().isoformat(),
                    "conditions": "local",
                    "limitations": "no hosting",
                },
                "ecosystem": "pypi",
                "version": "2.2",
                "offline": True,
                **kwargs,
            }
        ]
    )[0]


def test_versions():
    with closing(Catalog([row("a", version="2.1"), row("b"), row("c", ecosystem="other")])) as c:
        role = plan(c, {"tool": {"query": "lib", "python_version": ">=2.2,<3"}})["roles"]["tool"]
        assert role["selected"]["id"] == "private:b"
        assert role["rejections"] == {"version": 1}
        assert role["owner_review"][0]["reasons"] == ["version_unknown"]


@pytest.mark.parametrize(
    ("evidence", "target", "expected"),
    [
        ("tested", "2.2", "tested"),
        ("tested", "2.1", "unverified"),
        ("co_use", "2.2", "unverified"),
        ("declared", "2.2", "unverified"),
    ],
)
def test_pair_evidence(evidence, target, expected):
    link = {
        "kind": evidence,
        "version": "2.2",
        "target_version": target,
        "source": "https://example.org/",
        "target": "private:b",
        "test": "local integration test",
    }
    with closing(Catalog([row("a", relations=[link]), row("b", "sdk")])) as c:
        result = plan(c, {"library": "lib", "sdk": "sdk"})
        assert result["compatibility"] == expected


def test_reuse_and_cost():
    costs = {
        "currency": "USD",
        "months": 3,
        "variants": {"private:a": {"setup": 100, "monthly": 10}},
    }
    with closing(Catalog([row("a"), row("b")])) as c:
        comparison = plan(c, {"one": "lib", "two": "lib"}, existing=["private:b"], costs=costs)[
            "comparison"
        ]
        assert comparison["current"]["total_cost"]["minor_units"] == 130
        assert comparison["reuse_only"]["introduced"] == []
        assert comparison["reuse_only"]["total_cost"]["minor_units"] is None
        assert comparison["alternatives"]
        with pytest.raises(ValueError):
            plan(c, {"one": "lib"}, costs=costs | {"months": True})


def test_solver_boundary():
    paid = row("a", cost="paid")
    with pytest.raises(ValueError):
        validate_selection({"one": [paid]}, {"one": paid}, Requirements())


def test_adapter():
    facts = [
        {"kind": "role", "key": "db", "value": "lib", "quote": "lib", "confidence": 0.95},
        {
            "kind": "required",
            "key": "offline",
            "value": False,
            "quote": "online",
            "confidence": 0.7,
        },
        {"kind": "preference", "key": "speed", "value": "fast", "quote": "fast", "confidence": 0.4},
    ]

    def adapter(prompt):
        assert "lib" in prompt
        return json.dumps({"facts": facts})

    with closing(Catalog([row("a", offline=False)])) as c:
        result = propose(c, "fast lib online", adapter, {"offline": True})
        assert result["interpretation"]["requirements"]["offline"]
        assert not result["preview"]["complete"]
        assert result["requires_human_review"]
    with pytest.raises(ValueError):
        interpret("lib", adapter)
    facts[1]["key"] = "allow_paid"
    with pytest.raises(ValueError):
        interpret("fast lib online", adapter)


def test_semantic_index(tmp_path, monkeypatch):
    import numpy as np

    from ai_stackfinder import semantic

    class Dummy:
        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 2))

    cache = tmp_path / "vectors.sqlite"
    cards = {c["id"]: c for c in [row("a"), row("b")]}

    def count():
        return semantic.index(cards, cache, Dummy(), "mock")[2]

    assert count() == 2
    assert count() == 0
    cards["private:a"]["summary"] = "changed"
    assert count() == 1
    cards.pop("private:b")
    assert count() == 0
    monkeypatch.setattr(semantic, "SCHEMA", "next")
    assert count() == 1


@pytest.mark.parametrize("kind", ["personal", "legacy", "other", "different-layout"])
def test_cache_rejects_unrelated_databases(tmp_path, kind):
    import sqlite3

    from ai_stackfinder import personal, semantic, storage

    path = tmp_path / "existing.sqlite"
    if kind == "personal":
        personal.observe(path, "verified:sqlite", "test", "preserve this")
    else:
        with closing(sqlite3.connect(path)) as db, db:
            if kind == "legacy":
                for statement in storage.DDL[:2]:
                    db.execute(statement)
            elif kind == "other":
                db.execute("CREATE TABLE unrelated(note TEXT)")
            else:
                db.execute("CREATE TABLE embeddings(id TEXT)")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="E5 cache"):
        semantic.index({"private:a": row("a")}, path, None, "mock")
    assert before == path.read_bytes()
    if kind == "personal":
        assert next(personal.export(path))["observation"]["body"] == "preserve this"
