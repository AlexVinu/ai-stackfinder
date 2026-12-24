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
            assert sorted(tool.name for tool in tools) == ["assess", "compare", "plan", "search"]
            assert all(tool.annotations.read_only_hint for tool in tools)
            for query in ("C++", "база данных", "xyznonexistent"):
                reply = await client.call_tool("search", {"query": query, "limit": 2})
                assert reply.data == cli("search", query, "--limit", "2")
            roles = {"build": {"query": "MCP server", "kind": "library"}, "absent": "NotHereQxy723"}
            report = (await client.call_tool("search", {"roles": roles})).data["roles"]
            assert report["build"]["results"][0]["name"] == "FastMCP"
            assert report["absent"]["external_search"]["action"] == "find_alternatives"
            roles["absent"] = {
                "query": roles["absent"],
                "resolution": {
                    "token": report["absent"]["external_search"]["token"],
                    "outcome": "declined",
                },
            }
            repeated = (await client.call_tool("assess", {"roles": roles})).data
            assert repeated["roles"]["absent"]["external_search"]["action"] == "stop"
            ids = {"x": {"ids": ["project:iroh"], "needs": ["hypothetical"]}}
            detail = (await client.call_tool("assess", {"roles": ids})).data
            assert detail == cli("assess", json.dumps(ids))
            response = await client.call_tool("compare", {"roles": ids})
            assert response.data == detail["comparison"]
            assert detail["roles"]["x"]["external_search"]["action"] == "verify_candidate"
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


def test_mcp_sdk_offline(tmp_path):
    pytest.importorskip("fastmcp")
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters

    # Install the audit hook before loading the application. No TCP, DNS or subprocess.
    script = """import sys,runpy
def deny(name,args):
    if name in ('socket.connect','socket.getaddrinfo','socket.bind','subprocess.Popen','os.system'):
        raise RuntimeError(name)
sys.addaudithook(deny)
sys.argv=['ai-stackfinder','mcp']
runpy.run_module('ai_stackfinder',run_name='__main__')
"""

    async def verify():
        params = StdioServerParameters(
            command=sys.executable, args=["-c", script], cwd=ROOT, env={"HOME": str(tmp_path)}
        )
        async with Client(params) as client:
            tools = await client.list_tools()
            assert sorted(tool.name for tool in tools.tools) == [
                "assess",
                "compare",
                "plan",
                "search",
            ]
            result = await client.call_tool("search", {"query": "C#"})
            assert result.structured_content == cli("search", "C#")
            roles = {"db": "SQLite", "cloud": "Neon Launch"}
            result = await client.call_tool("plan", {"roles": roles})
            assert result.structured_content == cli("plan", json.dumps(roles))

    asyncio.run(asyncio.wait_for(verify(), timeout=30))


def test_notes_are_opt_in(tmp_path):
    extra = ["--personal", str(tmp_path / "local.db")]
    cli("note", "lang:42", "local-only", *extra)
    assert "observations" not in cli("search", "C#", *extra)
    assert cli("search", "C++", "--with-notes", *extra)["observations"] == []
    reply = cli("plan", '{"language":"C#"}', "--with-notes", *extra)
    assert reply["observations"][0]["body"] == "local-only"
    assert reply["roles"]["language"]["selected"] is None


def test_reject_duplicate_constraints():
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "ai_stackfinder",
            "plan",
            '{"db":"SQLite"}',
            "--requirements",
            '{"offline":true,"offline":false}',
        ],
        capture_output=True,
        check=False,
        cwd=ROOT,
    )
    assert result.returncode == 2 and not result.stdout
