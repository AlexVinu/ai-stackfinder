"""Offline FastMCP stdio probe for the public snapshot. Run from repository root."""

import asyncio
import json
import os
import sys
from pathlib import Path

os.environ["FASTMCP_CHECK_FOR_UPDATES"] = "off"
os.environ["FASTMCP_TELEMETRY_MODE"] = "off"

from fastmcp import Client, FastMCP
from fastmcp.client.transports import StdioTransport

server = FastMCP("Catalog probe")


@server.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
def lookup_name(name: str) -> dict[str, list[str]]:
    """Find an exact product name in the bundled snapshot."""
    keys = []
    for path in sorted(Path("ai_stackfinder/resources/catalog").glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if name.casefold() == item["name"].casefold():
                    keys.append(item["id"])
    return {"keys": sorted(keys)}


async def check():
    transport = StdioTransport(
        command=sys.executable,
        args=["-IB", str(Path(__file__).resolve()), "--server"],
        env={key: "off" for key in ("FASTMCP_CHECK_FOR_UPDATES", "FASTMCP_TELEMETRY_MODE")},
        cwd=str(Path.cwd()),
    )
    async with Client(transport) as client:
        names = [tool.name for tool in await client.list_tools()]
        assert names == ["lookup_name"], names
        result = await client.call_tool("lookup_name", {"name": "C#"})
        print(names, result.data)
        assert "lang:42" in result.data["keys"] and "lang:41" not in result.data["keys"]


if __name__ == "__main__":
    if "--server" in sys.argv:
        server.run(transport="stdio", show_banner=False)
    else:
        asyncio.run(check())
