"""Stdio MCP relay used by run.py: forwards a session's READ calls to a running kb-mcp
listener, can replace the server instructions (the variable under test), and writes one
JSON line per call. It opens no database connection and refuses every write tool."""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import anyio
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

READ_TOOLS = {
    "search_memories", "search_graph", "find_entity", "get_entity", "entity_activity",
    "list_concepts", "concept", "list_doc_kinds", "expand", "get_memory", "list_memories",
    "search_skills", "get_skill", "get_skill_file",
}
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


async def main(a: argparse.Namespace) -> None:
    async with streamablehttp_client(a.url) as (r, w, _), ClientSession(r, w) as up:
        init = await up.initialize()
        text = Path(a.instructions).read_text() if a.instructions else init.instructions
        server: Server = Server("kb-mcp", instructions=text)

        @server.list_tools()
        async def _list():
            tools = [t for t in (await up.list_tools()).tools if t.name in READ_TOOLS]
            if a.note:
                for t in tools:
                    if t.name == "search_memories":
                        t.description += "\n\n" + Path(a.note).read_text()
            return tools

        @server.call_tool(validate_input=False)
        async def _call(name: str, arguments: dict):
            if name not in READ_TOOLS:
                raise ValueError(f"{name} is not served in an eval session")
            t0 = time.perf_counter()
            res = await up.call_tool(name, arguments)
            body = "".join(getattr(c, "text", "") for c in res.content)
            with open(a.log, "a") as f:
                f.write(json.dumps({
                    "tool": name, "args": arguments, "bytes": len(body.encode()),
                    "error": body[:200] if res.isError else None,
                    "ms": int((time.perf_counter() - t0) * 1000),
                    "ids": list(dict.fromkeys(UUID.findall(body)))}) + "\n")
            if res.isError:
                raise ValueError(body)
            # The upstream result whole: a tool with an outputSchema is rejected by the
            # client side when its structuredContent is dropped.
            return res

        async with stdio_server() as (sr, sw):
            await server.run(sr, sw, server.create_initialization_options())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:3000/mcp")
    p.add_argument("--instructions", help="file that replaces the server instructions")
    p.add_argument("--note", help="file appended to search_memories' description")
    p.add_argument("--log", required=True)
    anyio.run(main, p.parse_args())
