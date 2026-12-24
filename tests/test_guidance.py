import json
from contextlib import closing

import pytest

from ai_stackfinder.catalog import Catalog, open_catalog
from ai_stackfinder.guidance import MIN_COVERAGE, assess_roles, search_roles
from scripts.benchmarks.gaps import ROOT, run


@pytest.fixture(scope="module")
def catalog():
    with open_catalog() as c:
        yield c


def test_missing_known_and_wrong_type(catalog):
    for query in ("Git", "Neon Launch", "Neon Free", "FastMCP"):
        assert not catalog.search(query)["external_search"]
    paid = catalog.search("Neon Launch", requirements={"offline": True})
    assert paid["external_search"]["reason"] == "constraints"
    assert not paid["results"]
    missing = catalog.search("iroh", requirements={"platform": "example"})
    assert missing["external_search"]["action"] == "verify_candidate"
    assert "platform_unknown" in missing["external_search"]["missing"]
    server = catalog.search("FastMCP", kind="server")
    assert server["external_search"]["reason"] == "wrong_type_or_area"
    rows = [catalog.cards["dev:03c5a22e072ea3e6d924"]]
    with closing(Catalog(rows)) as c:
        result = search_roles(
            c,
            {
                "toolkit": "библиотека для создания MCP-сервера на Python",
                "real": "Fetch MCP Server",
                "p2p": "iroh",
            },
        )["roles"]
        assert result["toolkit"]["external_search"]["reason"] == "wrong_type_or_area"
        assert not result["real"]["external_search"]
        assert result["p2p"]["external_search"]["reason"] == "empty"


@pytest.mark.parametrize("outcome", ["unavailable", "unverified", "declined", "existing"])
def test_handled_hint_preserves_candidates(catalog, outcome):
    query = "storage NotHereZQ345"
    before = catalog.search(query)
    hint = before["external_search"]
    assert hint["reason"] == "weak_match" and query not in str(hint)
    assert not hint["permission_granted"]
    resolution = {"token": hint["token"], "outcome": outcome}
    after = catalog.search(query, resolution=resolution)
    assert after["results"] == before["results"] and after["external_search"]["action"] == "stop"
    assert (
        catalog.search("OtherZQ345", resolution=resolution)["external_search"]["action"] != "stop"
    )
    spec = {"ids": ["verified:sqlite"], "needs": ["unknown"]}
    first = assess_roles(catalog, {"db": spec})["roles"]["db"]
    assert first["external_search"]["action"] == "verify_candidate"
    spec["resolution"] = {"token": first["external_search"]["token"], "outcome": outcome}
    next_result = assess_roles(catalog, {"db": spec})["roles"]["db"]
    assert (
        next_result["external_search"]["action"] == "stop"
        and first["checks"] == next_result["checks"]
    )


def test_calibration(catalog):
    saved = json.loads((ROOT / "data/evaluation/gaps.json").read_text())
    assert run(catalog) == saved
    assert saved["test"]["threshold"] == MIN_COVERAGE


@pytest.mark.parametrize(
    "kwargs",
    [
        {"resolution": {"token": "x"}},
        {"needs": True},
        {"requirements": {"allow_paid": True}},
        {"requirements": {"offline": 3}},
        {"terms": "yes"},
    ],
)
def test_bad_calls(catalog, kwargs):
    with pytest.raises(ValueError):
        catalog.search("Git", **kwargs)


def test_discovery_duplicates_and_recheck(catalog, tmp_path, monkeypatch):
    from ai_stackfinder import catalog as mod
    from ai_stackfinder import personal, updates
    from ai_stackfinder.identity import inspect_cards
    from ai_stackfinder.validation import validated

    source = {
        "id": "private:new",
        "name": "Another name",
        "kind": "library",
        "areas": ["ai"],
        "summary": "wrapper",
    }
    cards = [
        source | {"name": "LLAMA_CPP_PYTHON"},
        source | {"url": "https://pypi.org/project/llama_cpp_python/"},
        source | {"repo": "https://github.com/abetlen/llama-cpp-python.git"},
    ]
    for item in cards:
        row = inspect_cards(catalog.cards, [item])[0]
        assert row["status"] == "review_existing" and "pypi:llama-cpp-python" in row["matches"]
    profile = tmp_path / "local.db"
    updates.edit(profile, "verified:sqlite", {"summary": "local"})
    with mod.open_catalog(profile) as c:
        assert c.search("SQLite")["results"][0]["summary"] == "local"
    monkeypatch.setattr(mod, "public_cards", lambda: iter(()))
    proposal = validated(
        [
            source
            | {
                "name": "iroh",
                "url": "https://docs.iroh.computer/",
                "evidence": {
                    "source": "https://docs.iroh.computer/",
                    "checked": "2026-01-01",
                    "conditions": "role only",
                    "limitations": "cost unknown",
                },
            }
        ]
    )
    with mod.open_catalog(profile) as c:
        assert c.search("iroh")["external_search"]["reason"] == "empty"
        assert inspect_cards(c.cards, proposal)[0]["status"] == "new"
    assert personal.add(profile, proposal) == {"added": 1}
    with mod.open_catalog(profile) as c:
        found = c.search("iroh")["results"][0]["id"]
        role = assess_roles(c, {"p2p": {"ids": [found]}})["roles"]["p2p"]
        assert not role["external_search"]
        assert role["checks"][found]["owner_review"] == ["cost_unknown"]
