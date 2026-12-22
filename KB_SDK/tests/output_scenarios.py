"""The scenarios of the output goldens for the `kb` command and the `kb-mcp` server, and
the driver that runs one of them: `python output_scenarios.py <scenario>`.

The harness is the engine package's (`KB_Core/tests/output_harness.py`, loaded by path:
it says what is captured, how it is normalised and how a golden is recorded), and the
rules are those of `KB_Core/tests/output_scenarios.py`: every scenario runs a real entry
point, stand-ins are set around it and never inside it, and a server is ended from inside
its own process, never by a signal.

`kb_mcp.server` is one of the modules `kb serve` starts with `python -m`, so it has a
scenario started as a module and scenarios started through `main()`:

- over stdio, as a client that spawns `kb-mcp` uses it. The driver gives the server a
  pipe for its standard input and reads its standard output through another, passing
  every byte on unchanged: it sends `initialize`, waits for the answer, sends one tool
  call, waits for that answer and closes the input, on which the server exits.
- over HTTP (`KB_MCP_TRANSPORT=http`), as the local listener of a service set runs it,
  started with `-m`: one `initialize` and one tool call, then uvicorn's `should_exit`.
- over HTTP behind the auth wall (`KB_MCP_AUTH`), as a public listener runs it: one
  request that is refused, then `should_exit`.

`SURFACE_SCENARIOS` names the scenarios whose output follows the public surface by
design. A change to the `kb` command's subcommands or options changes what `kb --help`
prints, so `kb_help` is re-recorded in the commit that makes such a change; no other
golden here may be re-recorded.

No scenario prints the full list of migrations: the one that shows the manual-mode
refusal runs on a database that lacks only the newest, whose file stem the harness
replaces.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
from pathlib import Path


def _harness():
    """The engine package's harness, loaded by path: this package's tests cannot import
    the sibling's `tests` package, and the two sit side by side in every checkout."""
    path = Path(__file__).resolve().parents[2] / "KB_Core" / "tests" / "output_harness.py"
    spec = importlib.util.spec_from_file_location("output_harness", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("output_harness", module)
    spec.loader.exec_module(module)
    return module


H = sys.modules.get("output_harness") or _harness()
Scenario = H.Scenario

# The module of this package's side that `kb serve` starts with `python -m`.
MODULES = ("kb_mcp.server",)

SURFACE_SCENARIOS: tuple[str, ...] = ("kb_help",)

SCENARIOS: dict[str, Scenario] = {}


def scenario(name: str, **settings):
    def register(run):
        SCENARIOS[name] = Scenario(run=run, **settings)
        return run
    return register


# A protocol line on stdout: which request it answers is this code's, the rest of it
# follows the locked version of the mcp package (its version, its capability list).
PROTOCOL = ((r'^\{"jsonrpc":"2\.0","id":(\d+),"result":.*\}$', r"<json-rpc result id=\1>"),
            (r'^\{"jsonrpc":"2\.0","id":(\d+),"error":.*\}$', r"<json-rpc error id=\1>"))

# Not a credential: long enough for the auth wall to accept as its shared secret.
INTERNAL_SECRET = "fake-internal-secret-for-output-goldens-0000"


# ---- the invented host ---------------------------------------------------------------------

def host_env(context, *, migrate: str | None = None) -> dict:
    """The support desk of `tests.hosts`: a kb.toml with one pull source, `tickets`,
    whose connector module sits beside it, and the database URL in a variable of the
    host's own."""
    from tests.hosts import write_config

    config = write_config(context.tmp, migrate=migrate)
    return {"KB_TENANTS_CONFIG": str(context.tmp / "tenants.toml"),
            "KB_CONFIG": str(config), "HOST_DATABASE_URL": context.dsn or "",
            "PYTHONPATH": str(context.tmp)}


def _host_env(context) -> dict:
    # A scenario with a database is given it as KB_DATABASE_URL; this host reads its own.
    return host_env(context)


def _strip_engine_url(env: dict) -> dict:
    env.pop("KB_DATABASE_URL", None)
    return env


# ---- kb ------------------------------------------------------------------------------------

@scenario("kb_help", argparse=True,
          env=lambda c: {"KB_TENANTS_CONFIG": str(c.tmp / "tenants.toml")})
def kb_help():
    """`kb --help`: the list of subcommands, which follows the public surface."""
    H.run_main("ego_os.cli", "--help", name="kb")


@scenario("kb_usage_help", argparse=True,
          env=lambda c: {"KB_TENANTS_CONFIG": str(c.tmp / "tenants.toml")})
def kb_usage_help():
    """`kb usage --help`: what the command that prints the recorded token counts offers."""
    H.run_main("ego_os.cli", "usage", "--help", name="kb")


@scenario("kb_config_show", env=_host_env)
def kb_config_show():
    """`kb config show`: every setting of the host's kb.toml with where it came from."""
    H.run_main("ego_os.cli", "config", "show", name="kb")


@scenario("kb_sync", env=_host_env, database=True)
def kb_sync():
    """`kb sync tickets` on a new database: the policy line on stderr, the result line on
    stdout."""
    os.environ.pop("KB_DATABASE_URL", None)
    H.run_main("ego_os.cli", "sync", "tickets", name="kb")


def _seed_older(context, database) -> None:
    from tests.hosts import migrate_as_an_older_engine

    migrate_as_an_older_engine(database, context.tmp / "older-migrations", lacking=1)


@scenario("kb_sync_manual_refusal", env=lambda c: host_env(c, migrate="manual"),
          seed=_seed_older, database=True)
def kb_sync_manual_refusal():
    """`kb sync` under `[database] migrate = "manual"` on a database that lacks the newest
    migration: one line that names it and `kb migrate`, exit status 1, nothing applied."""
    os.environ.pop("KB_DATABASE_URL", None)
    H.run_main("ego_os.cli", "sync", "tickets", name="kb")


@scenario("kb_migrate", env=_host_env, seed=_seed_older, database=True)
def kb_migrate():
    """`kb migrate` on a database that lacks the newest migration: the result it prints."""
    os.environ.pop("KB_DATABASE_URL", None)
    H.run_main("ego_os.cli", "migrate", name="kb")


@scenario("kb_migrate_list", env=_host_env, seed=_seed_older, database=True)
def kb_migrate_list():
    """`kb migrate --list`: what is pending, and nothing applied."""
    os.environ.pop("KB_DATABASE_URL", None)
    H.run_main("ego_os.cli", "migrate", "--list", name="kb")


@scenario("kb_config_check", env=_host_env, database=True)
def kb_config_check():
    """`kb config check` on the host's kb.toml."""
    os.environ.pop("KB_DATABASE_URL", None)
    H.run_main("ego_os.cli", "config", "check", name="kb")


# ---- kb-mcp --------------------------------------------------------------------------------

def mcp_env(context, **more: str) -> dict:
    """The MCP server on an install with no kb.toml: the database, no tenant registry,
    and one retired routing variable, whose warning the engine prints while the server
    builds its embedder."""
    return {"KB_TENANTS_CONFIG": str(context.tmp / "tenants.toml"),
            "KB_INFERENCE_PROVIDER": "anthropic", **more}


def _initialize(request_id: int) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                       "clientInfo": {"name": "output-goldens", "version": "0"}}}


INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}


def _search(request_id: int) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "method": "tools/call",
            "params": {"name": "search_memories", "arguments": {"query": "orchard"}}}


def _converse_over_stdio() -> threading.Thread:
    """Give this process a pipe for its standard input and put a pipe between its
    standard output and the real one. A helper thread passes every line the server
    writes on to the real stdout unchanged, and plays the client: `initialize`, then, once
    that is answered, the `initialized` notification and one tool call, then, once that
    is answered, the end of the input."""
    stdin_read, stdin_write = os.pipe()
    os.dup2(stdin_read, 0)
    os.close(stdin_read)
    real_stdout = os.dup(1)
    stdout_read, stdout_write = os.pipe()
    os.dup2(stdout_write, 1)
    os.close(stdout_write)
    if sys.stdout.seekable():
        # The capture that sends both streams to one file: Python opened `sys.stdout` on
        # a file, and descriptor 1 is a pipe now, as it is for every client of a stdio
        # server. Open it again the way Python opens a pipe.
        sys.stdout = open(1, "w", encoding=sys.stdout.encoding, errors=sys.stdout.errors,
                          closefd=False)

    def send(*messages: dict) -> None:
        os.write(stdin_write, "".join(json.dumps(m) + "\n" for m in messages).encode())

    def relay() -> None:
        send(_initialize(1))
        with os.fdopen(stdout_read, "rb") as lines:
            for line in lines:
                os.write(real_stdout, line)
                try:
                    answered = json.loads(line).get("id")
                except (ValueError, AttributeError):
                    continue
                if answered == 1:
                    send(INITIALIZED, _search(2))
                elif answered == 2:
                    os.close(stdin_write)

    thread = threading.Thread(target=relay, name="scenario-client")
    thread.start()

    def finish() -> None:
        # The server has returned, and its transport has closed `sys.stdout` behind it:
        # give descriptor 1 back, which ends the relay's input.
        os.dup2(real_stdout, 1)
        thread.join(timeout=30)

    return finish


@scenario("mcp_stdio", env=mcp_env, database=True, drop=H.MCP_LINES, subs=PROTOCOL,
          module="kb_mcp.server", starts="main")
def mcp_stdio():
    """`kb-mcp` over stdio, as its console script starts it: `initialize` and one
    `search_memories` call. Stdout holds the two protocol answers and nothing else; the
    engine's lines (the policy line, the retired-variable warning) are on stderr."""
    finish = _converse_over_stdio()
    try:
        H.run_main("kb_mcp.server", name="kb-mcp")
    finally:
        finish()


def _post(body: dict, session: str | None = None) -> tuple:
    headers = {"Content-Type": "application/json",
               "Accept": "application/json, text/event-stream"}
    if session:
        headers["mcp-session-id"] = session
    return H.request("POST", "/mcp", body=json.dumps(body).encode(), headers=headers)


def _http_client(server) -> None:
    _status, headers, _body = _post(_initialize(1))
    session = {key.lower(): value for key, value in headers.items()}.get("mcp-session-id")
    _post(INITIALIZED, session)
    _post(_search(2), session)


@scenario("mcp_http", database=True, drop=H.UVICORN_LINES + H.MCP_LINES,
          env=lambda c: mcp_env(c, KB_MCP_TRANSPORT="http", KB_MCP_PORT=str(c.port)),
          module="kb_mcp.server", starts="module")
def mcp_http():
    """`python -m kb_mcp.server` over HTTP, as the local listener of a service set is
    started: `initialize` and one `search_memories` call over streamable HTTP."""
    H.serve_until(_http_client)
    H.run_module("kb_mcp.server", name="kb-mcp")


def _refused_client(server) -> None:
    _post(_initialize(1))


@scenario("mcp_http_auth", database=True, drop=H.UVICORN_LINES + H.MCP_LINES,
          env=lambda c: mcp_env(c, KB_MCP_TRANSPORT="http", KB_MCP_PORT=str(c.port),
                                KB_MCP_AUTH="internal-secret",
                                KB_MCP_INTERNAL_SECRET=INTERNAL_SECRET,
                                KB_MCP_PUBLIC_HOSTNAME="kb.example.com"),
          module="kb_mcp.server", starts="main")
def mcp_http_auth():
    """`kb-mcp` over HTTP behind the auth wall, as a public listener is started: the
    server's line about its write tools, then one request without the shared secret,
    which the wall refuses and logs."""
    H.serve_until(_refused_client)
    H.run_main("kb_mcp.server", name="kb-mcp")


if __name__ == "__main__":
    os.chdir(H.tmp())
    H.track_pools()
    try:
        SCENARIOS[sys.argv[1]].run()
    finally:
        H.close_pools()
