import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ai_stackfinder import catalog, personal, sources, updates
from ai_stackfinder.planner import Requirements, assess
from scripts.import_data import markdown_links

CARD = {
    "id": "example:a",
    "name": "Tool A",
    "summary": "a tool",
    "kind": "cli",
    "areas": ["developer"],
    "url": "https://example.org/a",
}


@pytest.fixture
def empty(monkeypatch):
    monkeypatch.setattr(catalog, "public_cards", lambda: iter(()))


def test_review_and_rollback(empty, tmp_path):
    path = tmp_path / "mine.sqlite"
    first = updates.review(path, "example", [CARD], lambda _: "yes")["version"]
    personal.observe(path, "example:a", "test", "passed")
    updates.edit(path, "example:a", {"summary": "manual"})
    incoming = [dict(CARD, id="example:b", name="Tool B")]
    delta = updates.review(path, "example", incoming)
    assert delta["possible_matches"]["example:b"] == ["example:a"]
    with pytest.raises(ValueError):
        updates.review(path, "example", incoming, lambda _: "invalid")
    answers = iter(["example:a", "yes"])
    version = updates.review(path, "example", incoming, lambda _: next(answers))["version"]
    assert updates.review(path, "example", incoming) == {"version": version, "unchanged": True}
    with catalog.open_catalog(path) as db:
        card = db.search("Tool B")["results"][0]
        assert card["summary"] == "manual" and card["id"] == "example:a"
    updates.rollback(path, "example", first)
    assert updates.history(path)[-2]["changes"]["removed"] == ["example:a"]
    with catalog.open_catalog(path) as db:
        assert db.cards["example:a"]["summary"] == "manual"
    assert next(personal.export(path))["observation"]["body"] == "passed"


def test_concurrent_review(empty, tmp_path):
    path = tmp_path / "p.db"

    def interrupt(_):
        updates.review(path, "example", [dict(CARD, name="new")], lambda _: "yes")
        return "yes"

    with pytest.raises(ValueError, match="changed during"):
        updates.review(path, "example", [CARD], interrupt)
    assert updates.prior(path, "example")[1]["example:a"]["name"] == "new"


def test_draft(tmp_path):
    path = tmp_path / "p.db"
    card = dict(CARD, id="private:idea")
    rejected = updates.draft(path, card)["draft"]
    updates.decide(path, rejected, False, "not enough evidence")
    assert not list(personal.cards(path))
    accepted = updates.draft(path, card)["draft"]
    updates.decide(path, accepted, True, "tested")
    assert len(list(personal.cards(path))) == 1
    assert [r["state"] for r in updates.queue(path)] == ["rejected", "accepted"]
    with pytest.raises(ValueError):
        updates.decide(path, accepted, False, "attempt")


@settings(max_examples=25, deadline=None)
@given(
    st.lists(
        st.sampled_from(["rename", "repeat", "remove", "rollback", "edit"]), min_size=1, max_size=10
    )
)
def test_preservation(operations):
    from unittest.mock import patch

    with TemporaryDirectory() as work, patch.object(catalog, "public_cards", lambda: iter(())):
        path = Path(work) / "p.db"
        personal.add(path, [dict(CARD, id="private:mine", tags=[])])
        personal.observe(path, "example:a", "decision", "never pay")
        initial = updates.review(path, "example", [CARD], lambda _: "yes")["version"]
        before = list(personal.export(path))
        last = None
        for i, op in enumerate(operations):
            if op == "edit":
                last = str(i)
                updates.edit(path, "private:mine", {"summary": last})
            elif op == "rollback":
                updates.rollback(path, "example", initial)
            else:
                records = (
                    []
                    if op == "remove"
                    else [dict(CARD, name=str(i) if op == "rename" else "Tool A")]
                )
                updates.review(path, "example", records, lambda _: "yes")
                assert updates.review(path, "example", records)["unchanged"]
            assert list(personal.export(path)) == before
            with catalog.open_catalog(path) as db:
                assert db.cards["private:mine"]["summary"] == (last or CARD["summary"])


def test_checks():
    proof = {
        "checked": (date.today() - timedelta(days=181)).isoformat(),
        "conditions": "a",
        "limitations": "b",
        "source": CARD["url"],
    }
    row = dict(CARD, cost="free", pricing_hint="Paid", evidence=proof)
    assert assess(row, Requirements())[1] == ["stale", "contradictory_price"]
    assert list(markdown_links("- [**tool**](folder/a_(1).py)\n\n`[ignore](b)`")) == [
        ("tool", "folder/a_(1).py")
    ]


def test_online_is_explicit(monkeypatch):
    calls = []

    def mock(url):
        calls.append(url)
        return json.dumps({"info": {"name": "some-pkg", "version": "1.0"}}).encode()

    monkeypatch.setattr(sources, "fetch", mock)
    with pytest.raises(ValueError):
        sources.lookup("https://example.org/")
    assert not calls
    assert sources.lookup("Some_Pkg")["proposal"]["cost"] == "unknown"
    assert calls == ["https://pypi.org/pypi/some-pkg/json"]
    assert sources.verify(dict(CARD, id="verified:sqlite"))["requires_human_review"]
    assert calls[-1] == "https://sqlite.org/copyright.html"
