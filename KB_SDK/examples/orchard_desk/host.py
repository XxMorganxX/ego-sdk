"""Orchard Desk: an example application that embeds the engine, and runs.

Run in a directory that holds a `kb.toml` (the README beside this file says how to make
one), it does what a host does first:

1. opens the engine on the config, in this process;
2. applies the engine's migrations;
3. pulls the source `tickets`, whose connector is `orchard_desk/tickets.py`;
4. searches what it stored, the way an agent does: it starts the MCP server over stdio,
   calls the tool `search_memories`, and prints the text the tool returns.

It imports the standard library, public names of `ego_os` and the `mcp` client library,
which the `server` extra of `ego-os` installs. Everything in it is invented: the desk,
its tickets and the variable that holds its database URL.

No model takes part with the config the README has you write: the tickets are stored and
found by their words.

Exit status 0 when every step was done; 1, with one line of its own on stderr, when one
was not.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from ego_os import ConfigError, Engine, LoadedConfig, load_config

CONFIG = "kb.toml"
SOURCE = "tickets"
QUERY = "refund window"


def sync(config: LoadedConfig) -> None:
    """Open the engine, bring its tables up to date and pull the tickets once."""
    with Engine.open(config) as engine:
        # This host applies the migrations itself, each time it starts. That is its own
        # decision: `Engine.open` never migrates, and a team that sets
        # `[database] migrate = "manual"` leaves this call out and has an operator run
        # `kb migrate` instead.
        engine.migrate()
        result = engine.sync(SOURCE)
    # The result is printed whole. Its fields are not public yet, so this host reads none
    # of them; `kb sync tickets` prints the same pull as one summary line.
    print(f"synced {SOURCE}: {result}", flush=True)


async def search(query: str) -> list[str]:
    """What `search_memories` answers for `query`, as the texts the tool returned."""
    # `python -m ego_os` is the `kb` command, so this starts `kb mcp`: the MCP server on
    # the pipes of a subprocess, reading the `kb.toml` of this directory. It listens on
    # no port and stops when the block ends. `env` hands it this process's variables,
    # the database URL's among them; left out, the client library passes on only a
    # handful.
    server = StdioServerParameters(command=sys.executable, args=["-m", "ego_os", "mcp"],
                                   env=dict(os.environ))
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            found = await client.call_tool("search_memories", {"query": query})
    if found.isError:
        # The server's own account of it is in its log, on this process's stderr.
        raise RuntimeError("search_memories answered with an error")
    return [part.text for part in found.content if part.type == "text"]


def main() -> int:
    # The engine never prints: what it has to say are log records, under the logger
    # `kb_core`. Nothing shows them until the host says where they go. This host sends
    # them to stderr from INFO up; an application with logging of its own gives that
    # logger its own handler and level instead.
    engine_log = logging.getLogger("kb_core")
    engine_log.addHandler(logging.StreamHandler())
    engine_log.setLevel(logging.INFO)

    step = "reading the config"
    try:
        loaded = load_config(CONFIG)
        # The config names the variable the database URL is read from and never holds
        # the URL. Asked here, so that a variable that is not set is said by its name.
        url = loaded.config.database.url
        if url.resolve() is None:
            print(f"host.py: the variable {url.env_name} is not set; it holds the "
                  "database URL", file=sys.stderr)
            return 1
        step = "the sync"
        sync(loaded)
        step = "the search"
        for text in asyncio.run(search(QUERY)):
            print(text, flush=True)
    except ConfigError as exc:
        # What is wrong with `kb.toml`, in the engine's own words. The file holds no
        # secret (a URL or a key is named by its variable), so the message shows none.
        print(f"host.py: {' '.join(str(exc).split())}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Only the kind of failure: a database driver's complaint can repeat pieces of
        # the URL it was given, and that URL holds a password. `kb migrate --list` asks
        # the same database and says what is wrong without showing the URL.
        hint = "; kb migrate --list checks the database" if step == "the sync" else ""
        print(f"host.py: {step} failed ({type(exc).__name__}){hint}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
