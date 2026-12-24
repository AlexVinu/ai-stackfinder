import json
from contextlib import closing
from pathlib import Path

import pytest

from ai_stackfinder.catalog import Catalog, open_catalog
from ai_stackfinder.planner import plan
from scripts.benchmarks.tasks import EXACT, cases, evaluate


@pytest.fixture(scope="module")
def catalog():
    with open_catalog() as public:
        yield public


@pytest.mark.parametrize("query", EXACT)
def test_name_priority(catalog, query):
    for terms in (False, True):
        rows = catalog.search(query, terms=terms)["results"]
        assert rows[0]["name"].casefold() == query.casefold()
        assert all(r["match"] == "exact" for r in rows)


def test_intent(catalog):
    for query, kinds in [
        ("библиотека для создания MCP-сервера на Python", {"library", "sdk"}),
        ("build an MCP server in Python", {"library", "sdk"}),
        ("готовый MCP-сервер", {"server"}),
        ("сервер MCP", {"server"}),
        ("hosted MCP service", {"service"}),
        ("приложение P2P", {"app"}),
    ]:
        rows = catalog.search(query)["results"]
        assert rows and {c["kind"] for c in rows} == kinds
        role = plan(catalog, {"work": query}, limit=10)["roles"]["work"]
        assert role["selected"] is None
        assert [r["card"]["id"] for r in role["owner_review"]] == [c["id"] for c in rows]
    assert catalog.search("MCP server", kind="library")["results"][0]["name"] == "FastMCP"
    assert catalog.search("FastMCP", kind="server")["results"] == []
    assert catalog.search("Git", area="ai")["results"] == []


def test_equivalent_tasks(catalog):
    for query in ("P2P", "peer-to-peer", "прямая связь между устройствами"):
        hits = catalog.search(query, kind="library")["results"]
        assert {c["name"] for c in hits[:2]} == {"iroh", "libp2p"}


def test_source_grouping(catalog):
    (hit,) = catalog.search("llama.cpp")["results"]
    assert {s["id"] for s in hit["sources"]} == {
        "cncf:17e42f5b0067223337fb",
        "dev:d8843205ac8839eaa6a7",
    }
    assert len({s["url"] for s in hit["sources"]}) == 2
    (wrapper,) = catalog.search("llama-cpp-python")["results"]
    assert "sources" not in wrapper
    base = catalog.cards[hit["id"]]
    variant = dict(base, id="other:id", version="2")
    with closing(Catalog([base, variant, dict(base, id="private:id")])) as c:
        assert len(c.search("llama.cpp")["results"]) == 3
    role = plan(catalog, {"engine": "llama.cpp"}, {"exclude": [hit["id"]]})["roles"]["engine"]
    assert role["rejections"] == {"excluded": 1}
    assert "sources" not in role["owner_review"][0]["card"]


def test_frozen_queries(catalog):
    baseline = json.loads(
        (Path(__file__).parents[1] / "data/evaluation/tasks-1.0.json").read_text()
    )
    assert len({(t["project"], t["split"]) for t in cases()}) == len(
        {t["project"] for t in cases()}
    )
    assert all(len(set(t["queries"])) == 4 for t in cases())
    scores = evaluate(lambda q: catalog.search(q)["results"])
    assert scores["metrics"]["test"]["hit5"] > baseline["metrics"]["test"]["hit5"]
    assert scores["metrics"]["dev"]["robust5"] >= 6
