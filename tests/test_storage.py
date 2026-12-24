import json
import sqlite3
from contextlib import closing

import pytest

from ai_stackfinder import personal, storage, updates
from ai_stackfinder.catalog import ROOT, open_catalog
from ai_stackfinder.validation import Card, validated

CARD = {
    "id": "private:one",
    "name": "One",
    "summary": "A private tool",
    "areas": ["developer"],
    "kind": "cli",
}


def test_published_schema():
    assert json.loads((ROOT / "card-v1.schema.json").read_text()) == Card.model_json_schema()


@pytest.mark.parametrize("old", [1, 2])
def test_legacy_and_restore(tmp_path, old):
    source = tmp_path / "old.sqlite"
    with closing(sqlite3.connect(source)) as db, db:
        for stmt in storage.DDL[: 2 if old == 1 else None]:
            db.execute(stmt)
        db.execute("INSERT INTO cards VALUES (?,?)", (CARD["id"], json.dumps(validated([CARD])[0])))
        db.execute("INSERT INTO observations(variant,kind,body) VALUES ('private:one','test','ok')")
    original = source.read_bytes()
    assert updates.history(source) == updates.queue(source) == []
    backup = tmp_path / "copy.sqlite"
    assert storage.copy_database(source, backup)["schema"] == 0
    destination = tmp_path / "other" / "restored.sqlite"
    result = storage.copy_database(backup, destination, restore=True)
    assert result["schema"] == 1 and result["counts"]["observations"] == 1
    assert list(personal.export(source)) == list(personal.export(destination))
    assert source.read_bytes() == original
    with pytest.raises(FileExistsError):
        storage.copy_database(backup, source, restore=True)
    personal.observe(source, CARD["id"], "note", "added")
    with storage.database(source) as db:
        assert storage.check(db)["schema"] == 1
    assert len(list(personal.export(source))) == 3


def test_transfer_all_layers(tmp_path):
    source = tmp_path / "first.sqlite"
    personal.add(source, validated([CARD]))
    updates.edit(source, "private:one", {"name": "Renamed"})
    updates.draft(source, dict(CARD, id="private:draft"))
    updates.review(
        source, "sample", [dict(CARD, id="sample:one", url="https://example.org")], lambda _: "yes"
    )
    second = tmp_path / "other" / "second.sqlite"
    storage.copy_database(source, second, restore=True)
    assert updates.history(source) == updates.history(second)
    assert updates.queue(source) == updates.queue(second)
    with open_catalog(second) as c:
        assert c.search("Renamed")["results"][0]["id"] == "private:one"
        assert "sample:one" in c.cards


@pytest.mark.parametrize(
    "setup",
    [
        "PRAGMA user_version=9",
        "CREATE TABLE other(x)",
        "CREATE TABLE cards(x)",
        "PRAGMA application_id=1234",
    ],
)
def test_foreign_db(tmp_path, setup):
    path = tmp_path / "foreign.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(setup)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        personal.add(path, validated([CARD]))
    assert path.read_bytes() == before


def test_invalid_payload_not_restored(tmp_path):
    path = tmp_path / "bad.sqlite"
    with storage.database(path, write=True) as db:
        db.execute("INSERT INTO cards VALUES ('private:bad','invalid json')")
    with pytest.raises(ValueError):
        storage.copy_database(path, tmp_path / "copy.sqlite", restore=True)
    assert not (tmp_path / "copy.sqlite").exists()


@pytest.mark.parametrize(
    "sql",
    [
        """INSERT INTO edits VALUES ('verified:sqlite','{"cost":"free"}')""",
        """INSERT INTO edits VALUES ('verified:sqlite','{"name":"old","name":"new"}')""",
        """INSERT INTO cards VALUES ('private:one','{"id":"private:one"}')""",
        """INSERT INTO drafts(payload) VALUES ('{"invalid":NaN}')""",
    ],
)
def test_invalid_stored_fields(tmp_path, sql):
    source = tmp_path / "bad.sqlite"
    with storage.database(source, write=True) as db:
        db.execute(sql)
    original = source.read_bytes()
    with pytest.raises(ValueError):
        storage.copy_database(source, tmp_path / "restored.sqlite", restore=True)
    assert source.read_bytes() == original
    assert not (tmp_path / "restored.sqlite").exists()


def test_legacy_missing_primary_key(tmp_path):
    path = tmp_path / "invalid.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE cards(id TEXT, payload TEXT NOT NULL)")
        db.execute(storage.DDL[1])
    before = path.read_bytes()
    with pytest.raises(ValueError, match="column layout"):
        personal.observe(path, "private:one", "test", "example")
    assert before == path.read_bytes()
