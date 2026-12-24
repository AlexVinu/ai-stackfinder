from contextlib import closing
from datetime import date

import pytest

from ai_stackfinder.assessment import NO, UNKNOWN, YES, assessment, optimize
from ai_stackfinder.catalog import Catalog, open_catalog
from ai_stackfinder.planner import plan

DB = "verified:sqlite"
SERVER = "verified:postgres"
PAID = "verified:neon-launch"
ROLES = {"db": {"ids": [DB, SERVER, PAID]}}


@pytest.fixture(scope="module")
def catalog():
    with open_catalog() as c:
        yield c


def test_controls(catalog):
    spec = {"transport": {"ids": ["project:iroh"], "needs": ["p2p"], "kind": "library"}}
    role = assessment(catalog, spec, {"offline": True})["roles"]["transport"]
    row = role["checks"]["project:iroh"]
    assert row["technical"] == UNKNOWN and row["cost"]["owner_required"]
    assert row["requirements"]["kind"]["status"] == YES
    assert row["requirements"]["offline"]["status"] == UNKNOWN
    assert row["requirements"]["feature:p2p"]["status"] == UNKNOWN
    assert not row["automatic"] and role["external_search"]["action"] == "verify_candidate"
    result = assessment(catalog, {"x": {"ids": [PAID, "missing", "lang:42"]}}, {"offline": True})
    rows = result["roles"]["x"]["checks"]
    assert rows[PAID]["technical"] == NO and rows[PAID]["requirements"]["offline"]["source"]
    assert rows["missing"]["technical"] == UNKNOWN
    assert not result["alternatives"]
    no_cost = assessment(catalog, {"x": {"ids": ["project:iroh"], "kind": "library"}})
    candidate = no_cost["roles"]["x"]["checks"]["project:iroh"]
    assert candidate["technical"] == YES and not candidate["automatic"]
    assert no_cost["roles"]["x"]["external_search"] is None


def test_equivalence(catalog):
    query = {"db": "SQLite", "server": "Neon Launch"}
    assert assessment(catalog, query, limit=5) == plan(catalog, query, limit=5)
    metric = {
        "role": "db",
        "label": "time",
        "direction": "min",
        "values": {DB: 2, SERVER: 1, PAID: 0},
    }
    result = assessment(catalog, ROLES, existing=[DB], criteria=[metric])
    assert result["comparison"] == optimize(catalog, ROLES, existing=[DB], criteria=[metric])
    assert result["reuse_only"]["best"]["selection"] == {"db": DB}
    assert result["alternatives"][0]["selection"] == {"db": SERVER}
    assert result["alternatives"][0]["migration"] is None
    assert result["comparison"]["excluded"]["db"][PAID]["owner_review"] == ["cost_paid"]
    assert optimize(catalog, ROLES)["best_count"] == 2
    assert not optimize(catalog, ROLES, only_existing=True)["feasible"]


def test_costs_and_evidence(catalog):
    costs = {
        "currency": "USD",
        "months": 3,
        "variants": {
            DB: {"code": 10, "data": 10, "testing": 20, "monthly": 5},
            SERVER: {"code": 0},
        },
    }
    result = assessment(catalog, ROLES, migration=costs)
    by_id = {s["selection"]["db"]: s for s in result["alternatives"]}
    assert by_id[DB]["migration"]["minor_units"] == 55
    assert by_id[SERVER]["migration"]["minor_units"] is None
    assert by_id[SERVER]["migration"]["missing"][SERVER] == ["data", "testing", "monthly"]
    with pytest.raises(ValueError):
        assessment(catalog, ROLES, migration={**costs, "months": True})
    with pytest.raises(ValueError):
        assessment(catalog, ROLES, migration={**costs, "variants": {DB: {"testing": -1}}})


def test_pair_and_set():
    evidence = {
        "source": "https://example.org",
        "checked": date.today().isoformat(),
        "conditions": "offline",
        "limitations": "fixture",
    }

    def row(key, **changes):
        return {
            "id": key,
            "name": key,
            "kind": "library",
            "areas": ["ai"],
            "mode": "local",
            "tags": [],
            "summary": "local",
            "cost": "free",
            "evidence": evidence,
            "version": "2.2",
            "ecosystem": "pypi",
            "ram_mb": 4,
            "features": ["test"],
            **changes,
        }

    link = {
        "target": "b",
        "kind": "tested",
        "version": "2.2",
        "target_version": "2.2",
        "source": "https://example.org",
        "test": "manual fixture",
    }
    roles = {"a": {"ids": ["a"], "python_version": ">=2", "needs": ["test"]}, "b": {"ids": ["b"]}}
    for changes, state in [
        ({}, "tested"),
        ({"target_version": "1"}, "unverified"),
        ({"kind": "declared"}, "declared"),
    ]:
        with closing(Catalog([row("a", relations=[link | changes]), row("b")])) as c:
            r = assessment(c, roles, {"ram_mb": 8})
            choice = r["alternatives"][0]
            assert choice["whole_stack"] == "unverified"
            assert choice["pairs"][0]["status"] == state
            assert not assessment(c, roles, {"ram_mb": 7})["alternatives"]
            blocked = assessment(c, {"a": {"ids": ["a"], "python_version": "<2"}})["roles"]["a"][
                "checks"
            ]["a"]
            assert blocked["technical"] == NO
            assert blocked["requirements"]["python_version"]["version"] == "2.2"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"only_existing": 1},
        {"existing": "x"},
        {"criteria": [{"role": "db", "label": "test", "direction": "min", "values": {DB: 1}}]},
        {
            "criteria": [
                {"role": "db", "label": "test", "direction": "min", "values": {DB: True, SERVER: 1}}
            ]
        },
    ],
)
def test_bad_arguments(catalog, kwargs):
    with pytest.raises(ValueError):
        assessment(catalog, ROLES, **kwargs)


def test_reuse_delta_and_missing(catalog):
    charges = {
        "currency": "USD",
        "months": 3,
        "variants": {
            i: {"code": k, "testing": 0, "data": 0, "monthly": 10}
            for k, i in enumerate((DB, SERVER))
        },
    }
    report = assessment(catalog, ROLES, existing=[DB], migration=charges)
    assert [r["difference_vs_reuse_minor_units"] for r in report["alternatives"]] == [0, 1]
    row = assessment(catalog, ROLES, existing=[DB], only_existing=True)["roles"]["db"]["checks"][
        SERVER
    ]
    assert not row["automatic"] and row["requirements"]["only_existing"]["status"] == NO
    assert (
        assessment(catalog, {"x": {"ids": []}})["roles"]["x"]["external_search"]["reason"]
        == "empty"
    )
    with pytest.raises(ValueError):
        optimize(catalog, {"x": {"ids": []}})
