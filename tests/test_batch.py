import asyncio
import sqlite3
import sys
from contextlib import closing
from datetime import date

import pytest

from ai_stackfinder import batch, personal, storage, updates
from ai_stackfinder.assessment import assessment
from ai_stackfinder.catalog import Catalog
from ai_stackfinder.validation import validated

A = {
    "id": "private:one",
    "name": "QZLocalOne",
    "kind": "library",
    "areas": ["ai"],
    "summary": "Demo card",
    "url": "https://example.org/one",
    "evidence": {
        "checked": date.today().isoformat(),
        "source": "https://example.org/one",
        "conditions": "role only",
        "limitations": "cost not checked",
    },
}
B = {
    "id": "private:two",
    "name": "QZLocalTwo",
    "kind": "library",
    "areas": ["ai"],
    "summary": "Second",
}
BATCH = [A, B]


def permit(path, token):
    path.touch(mode=0o600, exist_ok=True)
    path.write_text(token + "\n")


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "public_cards", lambda: iter(()))
    db = tmp_path / "local.db"
    with closing(Catalog([])) as c:
        yield batch.Batch(c, db, tmp_path / "approval")


def test_readonly_and_confirmation(local, monkeypatch):
    preview = batch.Batch(local.catalog, local.path).submit(BATCH)
    assert preview["token"] is None
    assert not local.path.exists()
    token = local.submit(BATCH)["token"]
    assert local.submit(BATCH, token)["status"] == "not_authorized"
    permit(local.approval, token)
    assert not local.submit([A, dict(B, summary="changed")], token)["saved"]
    assert not local.submit([B, A], token)["saved"]
    local.approval.chmod(0o644)
    assert not local.submit(BATCH, token)["saved"]
    local.approval.chmod(0o600)
    monkeypatch.setattr(batch.time, "monotonic", lambda: local.pending[1] + 1)
    assert not local.submit(BATCH, token)["saved"]
    assert not local.path.exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "verified:sqlite"},
        {"path": "/tmp/path"},
        {"url": "file:///tmp/x"},
        {"url": "https://example.org/other"},
        {"cost": "free"},
        {"offline": True},
        {"features": ["offline"]},
        {"evidence": None},
    ],
)
def test_bad_row_cancels_batch(local, changes):
    rows = [A, dict(B, **changes)] if "evidence" not in changes else [B, dict(A, **changes)]
    report = local.submit(rows)
    assert report["status"] == "invalid"
    assert [r["status"] for r in report["rows"]] == ["cancelled", "invalid_card"]
    assert not local.path.exists()


def test_success_dedup_and_recovery(local, tmp_path):
    personal.observe(local.path, "private:one", "note", "owner-only")
    preview = local.submit(BATCH)
    assert preview["status"] == "preview"
    before = local.path.read_bytes()
    token = preview["token"]
    permit(local.approval, token)
    assert local.path.read_bytes() == before
    saved = local.submit(BATCH, token)
    assert saved["saved"] and saved["added"] == 2
    assert local.submit(BATCH, token)["status"] == "unchanged"
    assert [i["state"] for i in updates.queue(local.path)] == ["accepted"] * 2
    assert local.submit([dict(B, summary="different")])["status"] == "conflict"
    assert local.submit([dict(A, id="private:alias")])["status"] == "conflict"
    result = local.catalog.search(A["name"])
    assert "owner-only" not in str(result)
    assert result["results"][0]["id"] == A["id"]
    assessed = assessment(local.catalog, {"role": {"ids": [A["id"]]}})
    assert not assessed["alternatives"]
    assert "cost_unknown" in assessed["roles"]["role"]["checks"][A["id"]]["owner_review"]
    backup = tmp_path / "copy"
    storage.copy_database(local.path, backup)
    dest = tmp_path / "restore"
    storage.copy_database(backup, dest, restore=True)
    with batch.profile_catalog(dest) as catalog:
        assert catalog.search(B["name"])["results"][0]["id"] == B["id"]
        assert "owner-only" not in str(catalog.cards)
    assert list(personal.export(dest)) == list(personal.export(local.path))


def test_rollback_and_retry(local, monkeypatch):
    token = local.submit(BATCH)["token"]
    permit(local.approval, token)
    real = updates.resolve_draft

    def fail(db, seq, accept, reason):
        if seq == 2:
            raise sqlite3.OperationalError("simulated failure")
        return real(db, seq, accept, reason)

    with monkeypatch.context() as context:
        context.setattr(updates, "resolve_draft", fail)
        result = local.submit(BATCH, token)
    assert result["status"] == "rolled_back"
    assert result["rows"][1]["error"] == "write_failed"
    assert all(r["status"] == "cancelled" for r in result["rows"])
    assert not list(personal.cards(local.path)) and not updates.queue(local.path)
    assert local.submit(BATCH, token)["added"] == 2


def test_concurrent_conflict(local):
    token = local.submit(BATCH)["token"]
    permit(local.approval, token)
    personal.add(local.path, validated([dict(B, summary="other writer")]))
    report = local.submit(BATCH, token)
    assert report["status"] == "conflict" and report["rows"][1]["status"] == "id_conflict"
    assert len(list(personal.cards(local.path))) == 1
    assert not updates.queue(local.path)


def test_revoke_mid_transaction(local, monkeypatch):
    token = local.submit(BATCH)["token"]
    permit(local.approval, token)
    actual = updates.insert_draft

    def revoke(db, card):
        local.approval.write_text("revoked")
        return actual(db, card)

    monkeypatch.setattr(updates, "insert_draft", revoke)
    assert local.submit(BATCH, token)["status"] == "rolled_back"
    assert not list(personal.cards(local.path))


def test_symlinks(local, tmp_path):
    token = local.submit(BATCH)["token"]
    control = tmp_path / "different"
    permit(control, token)
    local.approval.symlink_to(control)
    assert not local.submit(BATCH, token)["saved"]
    assert not local.path.exists()
    local.path.symlink_to(control)
    with pytest.raises(ValueError):
        batch.Batch(local.catalog, local.path, local.approval)


def test_stdio_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTMCP_CHECK_FOR_UPDATES", "off")
    monkeypatch.setenv("FASTMCP_TELEMETRY_MODE", "off")
    pytest.importorskip("fastmcp")
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    path = tmp_path / "catalog.sqlite"
    control = tmp_path / "approval"
    personal.observe(path, A["id"], "note", "secret-observation")
    before = path.read_bytes()

    async def verify():
        script = """import sys,runpy
def deny(name,args):
    if name in ('socket.connect','socket.getaddrinfo','socket.bind','socket.sendto','subprocess.Popen','os.system'):
        raise RuntimeError(name)
sys.addaudithook(deny)
sys.argv[0]='ai-stackfinder'
runpy.run_module('ai_stackfinder',run_name='__main__')
"""
        transport = StdioTransport(
            command=sys.executable,
            args=["-c", script, "mcp", "--profile", str(path), "--approval", str(control)],
        )
        async with Client(transport) as client:
            tools = {t.name: t for t in await client.list_tools()}
            assert not tools["add"].annotations.read_only_hint
            assert set(tools["add"].input_schema["properties"]) == {"cards", "confirm"}
            preview = (await client.call_tool("add", {"cards": BATCH})).data
            assert preview["status"] == "preview"
            assert str(tmp_path) not in str(preview)
            token = preview["token"]
            request = {"cards": BATCH, "confirm": token}
            assert not (await client.call_tool("add", request)).data["saved"]
            assert path.read_bytes() == before
            permit(control, token)
            assert (await client.call_tool("add", request)).data["added"] == 2
            assert (await client.call_tool("add", request)).data["status"] == "unchanged"
            found = (await client.call_tool("search", {"query": A["name"]})).data
            assert found["results"][0]["id"] == A["id"]
            assessed = (
                await client.call_tool("assess", {"roles": {"db": {"ids": [A["id"]]}}})
            ).data
            assert "secret-observation" not in str((found, assessed))
            assert not assessed["roles"]["db"]["checks"][A["id"]]["automatic"]

    asyncio.run(asyncio.wait_for(verify(), timeout=45))


def test_startup_paths(tmp_path):
    from ai_stackfinder.server import serve

    path = tmp_path / "shared"
    with pytest.raises(ValueError):
        serve(profile=path, cache=path)
    with pytest.raises(ValueError):
        serve(approval=path)
    assert not path.exists()


def test_lost_reply_and_refresh(local, monkeypatch):
    token = local.submit(BATCH)["token"]
    permit(local.approval, token)

    def failed_refresh():
        raise sqlite3.OperationalError("simulated failure")

    with monkeypatch.context() as context:
        context.setattr(local, "_refresh", failed_refresh)
        assert local.submit(BATCH, token)["status"] == "committed_refresh_required"
    assert local.submit(BATCH, token)["status"] == "unchanged"
    assert len(updates.queue(local.path)) == 2
    assert local.catalog.search(A["name"])["results"][0]["id"] == A["id"]


def test_approval_scope_and_alias_conflicts(local, tmp_path):
    key = local.submit(BATCH)["token"]
    permit(local.approval, key)
    with closing(Catalog([])) as other:
        second = batch.Batch(other, tmp_path / "other", local.approval)
        assert not second.submit(BATCH, key)["saved"]
    assert local.submit([A, dict(B, aliases=[A["name"]])])["status"] == "conflict"
    assert local.submit([A, A])["status"] == "conflict"
    assert local.submit([A])["token"] != key
    assert not local.submit(BATCH, key)["saved"]
    assert not local.path.exists()
