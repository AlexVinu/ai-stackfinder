from contextlib import closing
from datetime import date, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ai_stackfinder.catalog import Catalog, open_catalog
from ai_stackfinder.planner import plan

EVIDENCE = {
    "source": "https://example.org/",
    "checked": date.today().isoformat(),
    "conditions": "local",
    "limitations": "no hosting",
}


def candidate(key, name="store", **changes):
    return {
        "id": key,
        "name": name,
        "mode": "local",
        "summary": "database",
        "kind": "library",
        "areas": ["data"],
        "tags": [],
        "ram_mb": 4,
        "offline": True,
        "license": "MIT",
        "platforms": ["Linux"],
        "cost": "free",
        "evidence": EVIDENCE,
        **changes,
    }


@pytest.fixture(scope="module")
def catalog():
    with open_catalog() as catalog:
        yield catalog


@pytest.mark.parametrize(
    ("name", "reason"),
    [("Neon Launch", "cost_paid"), ("Neon Free", "cost_conditional"), ("C#", "cost_unknown")],
)
def test_review(catalog, name, reason):
    report = plan(catalog, {"db": name})
    role = report["roles"]["db"]
    assert not report["complete"]
    assert role["selected"] is None
    assert role["missing"] == "owner_review_required"
    assert reason in role["owner_review"][0]["reasons"]


@pytest.mark.parametrize("age", [0, 180, 181])
def test_local(catalog, monkeypatch, age):
    from ai_stackfinder import planner, updates

    checked = date.fromisoformat(catalog.cards["verified:sqlite"]["evidence"]["checked"])

    class SnapshotDate(date):
        @classmethod
        def today(cls):
            return checked + timedelta(days=age)

    monkeypatch.setattr(planner, "date", SnapshotDate)
    monkeypatch.setattr(updates, "date", SnapshotDate)
    result = plan(
        catalog,
        {
            "db": {"query": "база данных", "area": "data", "kind": "library"},
            "search": "полнотекстовый поиск",
        },
        {"offline": True},
        limit=1,
    )
    if age > 180:
        assert not result["complete"]
        assert result["roles"]["search"]["selected"] is None
        assert result["roles"]["search"]["owner_review"][0]["reasons"] == ["stale"]
        return
    assert result["complete"]
    assert result["compatibility"] == "unverified"
    assert [r["selected"]["id"] for r in result["roles"].values()] == [
        "verified:sqlite",
        "verified:fts5",
    ]


def test_hard_constraints(catalog):
    result = plan(
        catalog,
        {"cloud": "Neon Free", "db": "SQLite", "other": "noresultxxxyyy"},
        {"offline": True, "exclude": ["verified:sqlite"]},
    )
    cloud, db, other = result["roles"].values()
    assert cloud["rejections"] == {"network": 1} and not cloud["owner_review"]
    assert db["rejections"] == {"excluded": 1}
    assert other["missing"] == "no_match"


@pytest.mark.parametrize(
    "req",
    [
        {"offline": 1},
        {"offline": "true"},
        {"licence": "MIT"},
        {"exclude": "a"},
        {"ram_mb": False},
        {"ram_mb": -1},
        {"platform": ""},
        [],
    ],
)
def test_bad_constraints(catalog, req):
    with pytest.raises(ValueError):
        plan(catalog, {"storage": "database"}, req)


def test_combination():
    rows = [
        candidate("a", conflicts=["c"]),
        candidate("b"),
        candidate("c", "search"),
        candidate("d", "search", ram_mb=10),
    ]
    with closing(Catalog(rows)) as catalog:
        roles = {"db": "store", "search": "search"}
        report = plan(catalog, roles, {"ram_mb": 8}, limit=1)
        assert [r["selected"]["id"] for r in report["roles"].values()] == ["b", "c"]
        assert not report["roles"]["db"]["alternatives"]
        for restrictions in ({"ram_mb": 7}, {"exclude": ["b", "d"]}):
            partial = plan(catalog, roles, restrictions)
            assert not partial["complete"]
            assert "conflict_or_total_ram" in [r.get("missing") for r in partial["roles"].values()]
        assert plan(catalog, {"one": "store", "two": "store"}, {"ram_mb": 4})["complete"]


@given(
    cost=st.sampled_from(["free", "conditional", "paid", "unknown"]),
    proof=st.booleans(),
    offline=st.sampled_from([True, False, None]),
    license=st.sampled_from(["MIT", "other", None]),
    platform=st.sampled_from(["Linux", "other", None]),
    ram=st.one_of(st.none(), st.integers(1, 10)),
    exclude=st.booleans(),
    score=st.integers(),
)
def test_hard_rules_before_ranking(cost, proof, offline, license, platform, ram, exclude, score):
    first = candidate(
        "a",
        cost=cost,
        evidence=EVIDENCE if proof else None,
        offline=offline,
        license=license,
        platforms=[platform] if platform else [],
        ram_mb=ram,
        score=score,
        pricing_hint="Free",
    )
    req = {
        "offline": True,
        "platform": "Linux",
        "license": "MIT",
        "ram_mb": 5,
        "exclude": ["a"] if exclude else [],
    }
    with closing(Catalog([first, candidate("b")])) as catalog:
        role = plan(catalog, {"db": "store"}, req, limit=1)["roles"]["db"]
    eligible = (
        cost == "free"
        and proof
        and offline is True
        and license == "MIT"
        and platform == "Linux"
        and ram is not None
        and ram <= 5
        and not exclude
    )
    assert role["selected"]["id"] == ("a" if eligible else "b")
    assert all(c["id"] != "a" for c in role["alternatives"])


@pytest.mark.parametrize(
    "evidence",
    [
        {},
        True,
        {"source": "https://example.org/"},
        dict(EVIDENCE, checked="2999-01-01"),
        dict(EVIDENCE, checked="invalid"),
        dict(EVIDENCE, limitations=" "),
    ],
)
def test_unvalidated_claim(evidence):
    with closing(Catalog([candidate("a", evidence=evidence)])) as catalog:
        role = plan(catalog, {"db": "store"})["roles"]["db"]
        assert role["selected"] is None
        assert role["owner_review"][0]["reasons"] == ["cost_unverified"]
