"""`python -m kb_core.httpapi`: the HTTP read and search API as a process.

`kb serve` starts this module as its `http` service; run directly it is the same listener
without the supervisor. Either way it makes the same checks itself, in this order, and
each refusal is one line on stderr and exit status 1:

1. the `server` extra is installed;
2. `[http] enabled` is true. The listener is off unless a `kb.toml` switches it on: no
   variable does. A tenant's process (`KB_TENANT`) never reads a `kb.toml`, so there it
   is always off, and only the owner's database is ever served;
3. `kb_core.httpapi.auth.bind_plan` allows the bind: a host off loopback has a secret,
   and a secret that is set resolves to a strong value.

Only then is the database opened. The schema step is the one every shipped entry point
takes: it migrates unless `[database] migrate = "manual"`, where a schema that lacks a
migration stops the process. The memory API then refuses a stale schema in every case,
so the listener never serves from one.

The engine it opens is its own: `[http] pool_max` connections, and as many workers.
"""
from __future__ import annotations

import asyncio
import os

from kb_core import extras, logs
from kb_core.config import ConfigError, load_config
from kb_core.engine import open_or_exit, start_schema
from kb_core.httpapi import auth
from kb_core.httpapi.app import build_api
from kb_core.memories.aio import AsyncMemories
from kb_core.memories.errors import StartupError
from kb_core.memories.facade import Memories

try:
    import uvicorn
except ModuleNotFoundError as error:
    uvicorn = extras.stand_in("server", "the HTTP API", error)

# What every line this process prints about itself starts with.
LABEL = "httpapi"


def main() -> None:
    logs.configure_entry_point()
    env = os.environ
    extras.require_or_exit("server", "the HTTP API", "fastapi", "starlette", "uvicorn")
    try:
        loaded = load_config(env=env)
    except ConfigError as exc:
        raise SystemExit(f"[{LABEL}] config: {exc}") from None
    http = loaded.config.http
    if not http.enabled:
        where = loaded.path or "a kb.toml named by KB_CONFIG"
        raise SystemExit(f"[{LABEL}] config: http.enabled: the HTTP API is off; set "
                         f"[http] enabled = true in {where} to start it")
    try:
        plan = auth.bind_plan(http, env)
    except auth.BindRefused as exc:
        raise SystemExit(f"[{LABEL}] config: {exc}") from None
    engine = open_or_exit(LABEL, loaded, max_size=http.pool_max, env=env)
    try:
        start_schema(engine, LABEL)
        try:
            memories = Memories(engine)
        except StartupError as exc:
            raise SystemExit(f"[{LABEL}] {exc}") from None
        api = AsyncMemories(memories, workers=http.pool_max)
        try:
            app = build_api(api, plan, http)
            uvicorn.run(app, host=plan.host, port=plan.port,
                        proxy_headers=False,    # never take the client address from a header
                        access_log=False,       # the application writes its own line, without the URL
                        server_header=False)
        finally:
            asyncio.run(api.aclose())
    finally:
        engine.close()


if __name__ == "__main__":
    main()
