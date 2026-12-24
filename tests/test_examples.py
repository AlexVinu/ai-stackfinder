import json
from contextlib import closing

import pytest

from ai_stackfinder.catalog import Catalog
from ai_stackfinder.examples import record


@pytest.fixture
def catalog():
    rows = [
        {
            "id": key,
            "name": "Store",
            "kind": "library",
            "areas": ["data"],
            "summary": "Storage",
            "tags": [],
        }
        for key in ("test:a", "test:b")
    ]
    with closing(Catalog(rows)) as c:
        yield c


RAW = {
    "project": 42,
    "task": 1,
    "query": "Store",
    "requirements": {"offline": True},
    "external": [{"id": "external:Other", "miss": "absent"}],
    "agent": [{"id": "test:a", "status": "proposed", "reason": "fit"}],
    "owner": [{"id": "test:a", "status": "declined", "reason": "cost"}],
    "tests": [{"id": "external:Other", "status": "incompatible", "reason": "version"}],
}


def test_save_only_after_preview(catalog, tmp_path):
    folder = tmp_path / "local"
    preview = record(catalog, RAW, folder)
    assert not folder.exists()
    row = preview["preview"]
    assert row["order"] == ["test:a", "test:b"]
    assert row["outcomes"] == {
        "test:a": "unknown",
        "test:b": "unknown",
        "external:Other": "incompatible",
    }
    assert row["owner"] != row["agent"]
    token = preview["confirm"]
    with pytest.raises(ValueError):
        record(catalog, RAW | {"task": 2}, folder, token)
    with pytest.raises(ValueError):
        record(catalog, RAW, tmp_path / "another", token)
    assert not folder.exists()
    saved = record(catalog, RAW, folder, token)
    assert saved["saved"]
    f = folder / saved["file"]
    assert json.loads(f.read_text()) == row
    assert not f.stat().st_mode & 0o077
    assert record(catalog, RAW, folder, token)["unchanged"]
    catalog.cards["test:a"]["summary"] = "changed"
    with pytest.raises(ValueError):
        record(catalog, RAW, folder, token)
    assert list(folder.iterdir()) == [f]


@pytest.mark.parametrize(
    "change",
    [
        {"query": "test@example.org"},
        {"query": "read /home/me"},
        {"query": "Bearer abc"},
        {"project": "name"},
        {"order": ["test:b", "test:a"]},
        {"notes": "private"},
        {"owner": RAW["agent"]},
        {"agent": [{"id": "test:c", "status": "proposed", "reason": "fit"}]},
        {"external": [{"id": "test:a", "miss": "absent"}]},
        {"external": [{"id": "external:Other", "miss": "absent", "url": "https://example.org"}]},
        {"requirements": {"exclude": ["private:one"]}},
        {"tests": RAW["tests"] * 2},
        {"tests": [{"id": "test:a", "status": "passed", "reason": "confidential"}]},
    ],
)
def test_bad_input(catalog, tmp_path, change):
    with pytest.raises(ValueError):
        record(catalog, RAW | change, tmp_path)
    assert not list(tmp_path.iterdir())
