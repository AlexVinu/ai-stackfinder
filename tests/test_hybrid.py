import sqlite3
from contextlib import closing

import numpy as np
import pytest

from ai_stackfinder import semantic
from ai_stackfinder.catalog import Catalog
from ai_stackfinder.planner import plan


class MockModel:
    def __init__(self):
        self.texts = []

    def encode(self, texts, **kwargs):
        self.texts.extend(texts)
        return np.array(
            [[int("apple" in text), int("pear" in text)] for text in texts], dtype=np.float32
        )


def row(key, text, **extra):
    return {
        "id": key,
        "name": key,
        "summary": text,
        "areas": ["data"],
        "tags": [],
        "kind": "library",
        "mode": "local",
        "cost": "unknown",
        **extra,
    }


def test_reuse_private_and_public(tmp_path):
    cards = {"a": row("a", "apple"), "b": row("b", "pear")}
    db = tmp_path / "vectors.db"
    encoder = semantic.LocalEncoder(MockModel(), "test", db)
    assert encoder.refresh(cards) == 2
    assert encoder.refresh(cards) == 0
    cards["private:c"] = row("private:c", "private apple")
    assert encoder.refresh(cards) == 1
    assert encoder.refresh(cards) == 0
    cards["private:c"]["summary"] = "private pear"
    assert encoder.refresh(cards) == 1
    cards["a"]["summary"] = "apple pie"
    assert encoder.refresh(cards) == 1
    assert "private:c" in encoder.order("pear")[:2]
    cards.pop("private:c")
    assert encoder.refresh(cards) == 0
    assert "private:c" not in encoder.order("pear")
    with closing(sqlite3.connect(db)) as conn:
        assert set(conn.execute("SELECT id FROM embeddings")) == {("a",), ("b",)}


def test_hybrid_role_constraints_and_fallback(tmp_path, monkeypatch):
    mock = MockModel()
    monkeypatch.setattr(semantic, "load_model", lambda folder: (mock, "test"))
    with closing(
        Catalog([row("a", "apple"), row("b", "pear"), row("c", "pear", archived=True)])
    ) as c:
        semantic.configure(c, tmp_path, tmp_path / "cache.db")
        mock.texts.clear()
        assert c.search("a")["retrieval"] == {"mode": "exact"}
        assert not mock.texts
        assert c.search("a", kind="service")["results"] == []
        assert c.search("pear")["results"][0]["id"] == "b"
        assert c.search("pear", terms=True)["retrieval"]["mode"] == "bm25"
        role = plan(c, {"food": "pear"}, {"exclude": ["b"]})["roles"]["food"]
        assert role["selected"] is None and role["retrieval"]["mode"] == "rrf"
        assert [x["card"]["id"] for x in role["owner_review"]] == ["a"]

        def broken(*args, **kwargs):
            raise RuntimeError("local path must stay private")

        monkeypatch.setattr(mock, "encode", broken)
        assert c.search("pear")["retrieval"] == {"mode": "bm25", "fallback": "encoding_failed"}
        assert c.search("pear")["results"][0]["id"] == "b"


def test_missing_model(tmp_path):
    with closing(Catalog([row("a", "apple")])) as c:
        with pytest.raises(ValueError):
            semantic.configure(c, tmp_path, None)
        semantic.configure(c, tmp_path / "missing", tmp_path / "db")
        assert c.search("apple")["retrieval"] == {"mode": "bm25", "fallback": "encoder_unavailable"}
        assert not (tmp_path / "db").exists()
