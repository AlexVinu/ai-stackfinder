import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-S", "-m", "ai_stackfinder", *args], cwd=ROOT, timeout=30
        )
    )


def test_pure_python():
    assert cli("search", "C#")["results"][0]["id"] == "lang:42"


def test_stdio(monkeypatch):
    monkeypatch.setenv("FASTMCP_CHECK_FOR_UPDATES", "off")
    monkeypatch.setenv("FASTMCP_TELEMETRY_MODE", "off")
    pytest.importorskip("fastmcp")
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    async def verify():
        transport = StdioTransport(
            command=sys.executable,
            args=["-m", "ai_stackfinder", "mcp"],
            env={k: os.environ[k] for k in ("FASTMCP_CHECK_FOR_UPDATES", "FASTMCP_TELEMETRY_MODE")},
            cwd=str(ROOT),
        )
        async with Client(transport) as client:
            tools = await client.list_tools()
            assert sorted(tool.name for tool in tools) == ["plan", "search"]
            assert all(tool.annotations.read_only_hint for tool in tools)
            for query in ("C++", "база данных", "xyznonexistent"):
                reply = await client.call_tool("search", {"query": query, "limit": 2})
                assert reply.data == cli("search", query, "--limit", "2")
            terms = await client.call_tool(
                "search", {"query": "embedded SQL database", "terms": True}
            )
            assert terms.data == cli("search", "embedded SQL database", "--terms")
            roles = {"db": "SQLite", "api": "Neon Launch", "missing": "nosuchnamezz"}
            requirements = {"offline": True}
            reply = await client.call_tool("plan", {"roles": roles, "requirements": requirements})
            assert reply.data == cli(
                "plan", json.dumps(roles), "--requirements", json.dumps(requirements)
            )

    asyncio.run(verify())


def test_personal_cli(tmp_path):
    source = tmp_path / "example.yaml"
    source.write_text(
        "- id: private:mytool\n  kind: cli\n  name: LocalTestTool\n  areas: [developer]\n  summary: Example\n",
        encoding="utf-8",
    )
    personal = ["--personal", str(tmp_path / "personal.sqlite")]
    cmd = [sys.executable, "-m", "ai_stackfinder", "add", str(source), *personal]
    for count in (1, 0):
        assert json.loads(subprocess.check_output(cmd, cwd=ROOT)) == {"added": count}
    assert cli("search", "LocalTestTool", *personal)["results"][0]["id"] == "private:mytool"
    assert cli("note", "private:mytool", "worked", "--kind", "test", *personal) == {
        "recorded": "private:mytool"
    }
    exported = subprocess.check_output(
        [sys.executable, "-S", "-m", "ai_stackfinder", "export", *personal], cwd=ROOT
    )
    card, note = map(json.loads, exported.splitlines())
    assert card["card"]["id"] == note["observation"]["id"] == "private:mytool"
    assert note["observation"]["body"] == "worked"
