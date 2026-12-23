"""An example host: an application that embeds the engine, written for a type checker.

This file is the caller that the packages' type information is for. It imports the
standard library and the public names of `ego_os`, and nothing else, and it uses the
engine only through what those names promise: `Engine.open` as a context manager,
`migrate`, `sync` and `push`, and, for the part of the host that runs on asyncio, the
memory API's async form, `AsyncMemories`, as `KB_SDK/README.md` shows it under "From an
asyncio host" (a test holds the guide to this file). Everything in it is invented: the Orchard Labs help desk,
its connector module `orchard_desk.connectors` (named by import path, as a `kb.toml`
names one, and defined nowhere), and the variable that holds its database URL.

It is checked, not run. `scripts/ci/typecheck.sh` builds the five wheels, installs them
into a new environment and runs `mypy --strict` on this file against those installed
packages, with the `mypy.ini` beside it. So what passes here is what a host that
installed the wheels gets from its own checker.

Two spellings below are the ones a type checker accepts today. The source list is given
as the keyword `source`, the name a `kb.toml` uses, and as a tuple; an interval is a
`timedelta`. The models also take `sources=[...]` and `every="5m"` when they run, and a
checker rejects both.
"""
from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta

from ego_os import (
    AsyncMemories,
    ConfigError,
    Database,
    Engine,
    EngineConfig,
    LoadedConfig,
    Secret,
    Source,
    __version__,
    load_config,
)

# No `enrichment=` is given: a config runs no LLM pass until it says so, with
# `enrichment=Enrichment(llm_passes=True)` (`Enrichment` is exported by `ego_os` too), and
# this host only stores what it syncs and what it is pushed.
CONFIG = EngineConfig(
    database=Database(url=Secret.env("ORCHARD_KB_DATABASE_URL"), schema="kb"),
    source=(
        # Pulled on a schedule: the help desk's tickets.
        Source(name="tickets", connector="orchard_desk.connectors:Tickets",
               every=timedelta(minutes=5)),
        # Pushed by the host as they happen: the monitoring alerts.
        Source(name="alerts", connector="orchard_desk.connectors:Alerts", enrich=False),
    ),
)


def main(argv: list[str]) -> int:
    """Open the engine on the config above, or on the `kb.toml` named as the first
    argument, bring the schema up to date, pull the tickets once and stage one alert."""
    try:
        config: EngineConfig | LoadedConfig = load_config(argv[1]) if len(argv) > 1 else CONFIG
        with Engine.open(config) as engine:
            applied: list[str] = engine.migrate()
            print(f"ego-os {__version__}: applied {len(applied)} migration(s)")
            engine.sync("tickets")
            inbox_id: int = engine.push(
                "alerts", external_id="alert-1041",
                payload={"title": "The printer on the second floor is offline"})
            print(f"staged alert-1041 as inbox event {inbox_id}")
    except ConfigError as error:
        print(f"the config was refused: {error}", file=sys.stderr)
        return 2
    return 0


# The part of the host that serves requests on asyncio. `lifespan` is what an ASGI
# application's lifespan hook holds; the handler is a coroutine of the host's own.
@asynccontextmanager
async def lifespan(app: object) -> AsyncIterator[AsyncMemories]:
    # The schema is migrated at deploy time (kb migrate); open() refuses one that is behind.
    async with await AsyncMemories.open(CONFIG, max_size=16) as memories:
        yield memories


async def remember_and_ask(memories: AsyncMemories, user: str, question: str) -> str:
    await memories.add(f"{user} asked: {question}", under=f"users.u_{user}")
    async with asyncio.timeout(5):                  # a call the host will not wait on
        found = await memories.search(question, under=f"users.u_{user}", limit=5)
    if found.confidence.level == "none":
        return "nothing found"
    return found.for_model()                        # framed text, for the host's model


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
