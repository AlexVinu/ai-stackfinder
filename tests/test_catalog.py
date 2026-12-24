import json
from contextlib import closing

import pytest

from ai_stackfinder import personal
from ai_stackfinder.catalog import ROOT, Catalog, open_catalog, public_cards
from ai_stackfinder.validation import read_cards, validated
from scripts.import_data import save


@pytest.fixture(scope="module")
def catalog():
    with open_catalog() as catalog:
        yield catalog


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("C", "lang:41"),
        ("c#", "lang:42"),
        ("C++", "lang:43"),
        ("CSharp", "lang:42"),
        ("cpp", "lang:43"),
    ],
)
def test_exact(catalog, query, expected):
    rows = catalog.search(query)["results"]
    assert {r["id"] for r in rows if r["kind"] == "language"} == {expected}
    assert all(r["match"] == "exact" for r in rows)


def test_hits(catalog):
    assert len(catalog.search("HTTPie")["results"]) >= 2
    assert catalog.search("база данных") == catalog.search("database")
    assert catalog.search("полнотекстовый поиск")["results"][0]["id"] == "verified:fts5"
    assert catalog.search("xqzxnotincatalog")["results"] == []
    assert catalog.search("turing")["results"]
    assert catalog.search('" OR 1 = 1 --')["results"] == []
    assert catalog.search("C#")["results"]


def test_fuzzy(catalog):
    pytest.importorskip("rapidfuzz")
    result = catalog.search("sqllite", fuzzy=True)
    assert not result["results"]
    assert "sqlite" in result["suggestions"]


@pytest.mark.parametrize("query", ["", " ", None, "\0", "a" * 161])
def test_invalid(catalog, query):
    with pytest.raises(ValueError):
        catalog.search(query)


def test_snapshot(catalog, tmp_path):
    count = 0
    for path in sorted((ROOT / "catalog").glob("*.jsonl")):
        rows = read_cards(path)
        count += len(rows)
        dest = tmp_path / path.name
        save(dest, rows + rows)
        assert dest.read_bytes() == path.read_bytes()
    assert count == len(catalog.cards)
    assert all(c["source_key"] for c in catalog.cards.values())


CARD = {
    "id": "private:one",
    "name": "SecretDemo",
    "summary": "My own tool",
    "areas": ["developer"],
    "kind": "cli",
}


def test_private_import(tmp_path, catalog):
    path = tmp_path / "cards.yml"
    path.write_text("- " + json.dumps(CARD) + "\n")
    cards = read_cards(path)
    db = tmp_path / "personal.db"
    assert personal.add(db, cards) == {"added": 1}
    personal.observe(db, "private:one", "decision", "keep")
    personal.observe(db, "lang:42", "test", "passed")
    assert personal.add(db, cards) == {"added": 0}
    assert not catalog.search("SecretDemo")["results"]
    with open_catalog(db) as local:
        assert local.search("SecretDemo")["results"][0]["id"] == "private:one"
        assert "keep" not in str(local.search("SecretDemo"))
    previous = list(personal.export(db))
    assert len(previous) == 3
    with pytest.raises(ValueError):
        personal.add(db, validated([dict(CARD, id="private:another"), dict(CARD, name="changed")]))
    assert list(personal.export(db)) == previous
    with pytest.raises(ValueError):
        personal.add(db, [dict(CARD, id="lang:42")])


def test_stable_id_and_dictionary(tmp_path):
    (tmp_path / "catalog").mkdir()
    (tmp_path / "identities.json").write_text('{"dev:new":"dev:old"}')
    (tmp_path / "catalog/dev.jsonl").write_text(
        json.dumps(dict(CARD, id="dev:new", name="Rename", tags=[]))
    )
    dictionary = tmp_path / "dict.json"
    dictionary.write_text('{"новое":["rename"]}')
    with closing(Catalog(public_cards(tmp_path), dictionary)) as local:
        hit = local.search("новое")["results"][0]
        assert hit["id"] == "dev:old" and hit["source_key"] == "dev:new"


@pytest.mark.parametrize(
    "changes",
    [
        {"cost": "free"},
        {"cost": "paid"},
        {"areas": ["nonsense"]},
        {"unknown": 1},
        {"offline": "no"},
        {"ram_mb": True},
        {"mode": "cloud", "offline": True},
        {"url": "javascript:alert(1)"},
    ],
)
def test_validation(changes):
    with pytest.raises(ValueError):
        validated([dict(CARD, **changes)])


def test_conflicting_duplicates(tmp_path):
    with pytest.raises(ValueError):
        save(tmp_path / "out.jsonl", [CARD, dict(CARD, name="Other")])
    assert not (tmp_path / "out.jsonl").exists()


@pytest.mark.parametrize(
    ("suffix", "data"),
    [
        (".yaml", "- cost: paid\n  cost: free\n"),
        (".jsonl", '{"cost":"paid","cost":"free"}'),
    ],
)
def test_repeated_cost(tmp_path, suffix, data):
    path = tmp_path / ("input" + suffix)
    path.write_text(data)
    with pytest.raises(ValueError, match="unique"):
        read_cards(path)


def test_yaml_safe_loader(tmp_path):
    path = tmp_path / "input.yaml"
    path.write_text("- !!python/tuple [1,2]")
    with pytest.raises(ValueError, match="Invalid card YAML"):
        read_cards(path)
