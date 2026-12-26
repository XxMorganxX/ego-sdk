"""`kb doctor`: say which part of an install works, and what to do about one that does not.

    kb doctor [--config PATH]

Seven checks, in this order, one line each on stdout:

    config         the kb.toml and its inference routing file load, and an engine would
                   open with them
    database       it answers, and it is one the engine may work in
    extensions     ltree, vector and pg_trgm
    migrations     the engine's tables are there and current
    notes folder   the folder of each enabled Obsidian source can be read
    embedder       it answers one embed with a vector of the stored width, and the vectors
                   the database holds are its own
    MCP listener   the listener `kb serve` starts answers an MCP `initialize`

A line starts with `passed`, `failed` or `skipped`, then the check and what was found. A
`failed` line ends with the fix. A check is `skipped`, with the reason, when it needs one
that failed, when the config leaves its part off, and when `kb serve` has yet to build what
it looks at. So one fault is one `failed` line. The listener is part of that rule: when
nothing listens and something above is a reason for `kb serve` not to start, that reason is
the fault, and the listener is skipped; when `kb serve` would refuse for a reason no check
above looks at (a key the LLM passes need, a prompt), the listener's line gives it.

**It reads, and writes nothing.** The database is opened by one connection of this
command's own whose every transaction is `READ ONLY`, so the server refuses a write; never
through `Engine.open`, and no schema, extension or table is created and no migration
applied. An empty database is not a fault and is still empty afterwards. Nothing is started
either. The embedder is sent one fixed text (`kb_core.inference_probe.EMBED_PROBE_TEXT`,
never a note), and not even that when the database already names another embedder. The MCP
session the last check opens is closed again.

**A `kb.toml` is needed.** With none given, named by `KB_CONFIG` or in the working
directory, the first check fails and says so. The other commands would go on with the
environment alone; here that would report the parts of an install nobody described.

**Every wait is bounded**: five seconds to connect to the database, fifteen for one question
to it and twenty for all of them, thirty for the embedder, which may load its model first,
and five for the listener's answer. The limits are this command's own, so a server, or a
proxy before it, that takes the connection and then goes quiet is given up on too.

No line holds the database URL, a password or a key: a secret is named by the variable that
holds it. Exit status 0 when no check failed, 1 when one did, 2 for a usage error.

It runs in an install without extras. The listener is asked over plain HTTP, without the
MCP library; where the `server` extra is not installed and nothing listens, that check is
skipped, because such an install starts no listener.
"""
from __future__ import annotations

import json
import os
import shlex
import socket
import sys
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from kb_core.config import LoadedConfig
    from kb_core.config.models import Database
    from kb_core.embedding import EmbeddingIdentity
    from kb_core.inference_probe import EmbedProbe
    from kb_core.inference_routing import EmbedderConfig

    # The embedder a database records, and whether it holds vectors.
    _Record = tuple[EmbeddingIdentity | None, bool]

_PROG = "kb doctor"
_DSN_ENV = "KB_DATABASE_URL"

PASSED, FAILED, SKIPPED = "passed", "failed", "skipped"

_CONFIG, _DATABASE, _EXTENSIONS, _MIGRATIONS, _NOTES, _EMBEDDER, _LISTENER = NAMES = (
    "config", "database", "extensions", "migrations", "notes folder", "embedder",
    "MCP listener")

_CONNECT_SECONDS = 5
_QUERY_SECONDS = 15
_DATABASE_SECONDS = 20.0
_EMBED_SECONDS = 30.0
_LISTENER_SECONDS = 5.0

# The port Ollama listens on. An embedder there, on this machine, is given Ollama's own
# commands as its fix.
_OLLAMA_PORT = 11434

# What the engine's MCP server calls itself in its answer to `initialize`. Written here
# because the server's package is not in every install; a test asks the real listener.
MCP_SERVER_NAME = "kb-mcp"

# The most of an answer on the listener's port that is read before it is called another
# program's.
_ANSWER_BYTES = 1_000_000


@dataclass(frozen=True)
class Check:
    """One line of the report. `stops_serve` is whether the fault is one `kb serve` refuses
    to start with, which is what makes a silent listener its consequence."""

    name: str
    status: str
    detail: str
    stops_serve: bool = False

    def __str__(self) -> str:
        # A refusal of the engine's may be several lines: the problem, then the SQL.
        return f"{self.status:<7}  {self.name:<12}  {' '.join(self.detail.split())}"


def main(config: str | None = None, *, env: Mapping[str, str] | None = None) -> int:
    """Run the checks and return the exit status. `config` is the path given on the command
    line, if any, and `env` the environment to read (the process's own when omitted)."""
    from kb_core.config import tenant_process

    env = os.environ if env is None else env
    if tenant_process(env) is not None:
        print(f"{_PROG}: checks the owner's install, and KB_TENANT names a tenant",
              file=sys.stderr, flush=True)
        return 2
    failed = False
    for check in run_checks(config, env):
        print(check, flush=True)
        failed = failed or check.status == FAILED
    return 1 if failed else 0


def run_checks(config: str | None, env: Mapping[str, str]) -> Iterator[Check]:
    """Every check in order, each given out as soon as it is made."""
    first, loaded, embedder = _config(config, env)
    yield first
    if loaded is None:
        yield from (Check(name, SKIPPED, "needs the config") for name in NAMES[1:])
        return

    option = "" if config is None else f" --config {shlex.quote(config)}"
    stops = first.stops_serve
    checks, record = _database(loaded, env, option)
    for check in checks:
        yield check
        stops = stops or check.stops_serve
    yield _notes_folder(loaded)
    check = _embedder(loaded, env, embedder, record)
    yield check
    yield _listener(loaded, env, option, stops=stops or check.stops_serve)


# ---- the config -----------------------------------------------------------------------------

def _config(explicit: str | None, env: Mapping[str, str],
            ) -> tuple[Check, LoadedConfig | None, EmbedderConfig | None]:
    """The first check, with the config and the embedder its routing names. The config is
    judged as `kb config check` judges it, and the routing file as `kb serve` reads it. A
    routing file that does not load is a fault of this check, and leaves the config to the
    others; only the embedder needs the routing."""
    from ego_os import serve
    from kb_core.config import ConfigError, command_config_path, load_config
    from kb_core.config.cli import check_loaded, check_preferences_loaded
    from kb_core.engine import engine_env
    from kb_core.policy import PolicyError

    try:
        loaded = load_config(command_config_path(explicit, env=env), env=env)
        if loaded.path is None:
            return Check(_CONFIG, FAILED, "there is no kb.toml in this directory and "
                         "KB_CONFIG names none; run kb doctor where yours is, give "
                         "--config PATH, or write one with kb init"), None, None
        check_loaded(loaded)
        check_preferences_loaded(loaded, env)
    except (ConfigError, PolicyError, OSError) as exc:
        return Check(_CONFIG, FAILED, str(exc)), None, None
    try:
        embedder, _, _ = serve.read_routing(engine_env(loaded.config, env))
    except serve.ServeRefusal as exc:
        return Check(_CONFIG, FAILED, str(exc), stops_serve=True), loaded, None
    return Check(_CONFIG, PASSED, str(loaded.path)), loaded, embedder


# ---- the database ---------------------------------------------------------------------------

def _database(loaded: LoadedConfig, env: Mapping[str, str], option: str,
              ) -> tuple[list[Check], _Record | None]:
    """The database, its extensions and its migrations, with what it records about its
    embedder: None when that was not read."""
    import psycopg
    from psycopg.rows import dict_row

    from ego_os import serve
    from kb_core.db import SchemaRefusal, connect

    settings = loaded.config.database
    variable = settings.url.env_name or _DSN_ENV

    def fault(detail: str) -> tuple[list[Check], None]:
        return [Check(_DATABASE, FAILED, detail, stops_serve=True),
                Check(_EXTENSIONS, SKIPPED, "needs the database"),
                Check(_MIGRATIONS, SKIPPED, "needs the database")], None

    dsn = (settings.url.resolve(env) or "").strip()
    if not dsn:
        return fault(f"the environment variable {variable} is not set; set it to the "
                     "database URL")
    try:
        reason = serve.safe_reason(dsn, variable)
    except serve.ServeRefusal as exc:
        return fault(f"{exc}; correct {variable}")
    try:
        # `connect` with no schema only connects. The start-up check of a schema of the
        # engine's own is made below, where its refusals can be told apart.
        conn = connect(dsn, connect_timeout=_CONNECT_SECONDS, row_factory=dict_row)
    except psycopg.Error as exc:
        return fault(f"the database {variable} names cannot be reached ({reason(exc)}); "
                     f"start Postgres, or correct {variable}")
    given_up = threading.Event()
    try:
        with _cut_off(conn, _DATABASE_SECONDS, given_up):
            # Every transaction begins READ ONLY. Said there and not as a setting of the
            # session, because a connection pooler may hand its session to a client next. The
            # settings below go with the transaction for the same reason.
            conn.read_only = True
            conn.execute(f"SET LOCAL statement_timeout = '{_QUERY_SECONDS}s'")
            checks, record = _examine(conn, settings, option,
                                      embeds=loaded.config.embedding.enabled)
            conn.rollback()
    except SchemaRefusal as exc:
        return fault(str(exc))
    except psycopg.errors.QueryCanceled:
        return fault(f"the database {variable} names took a question and did not answer it "
                     f"within {_QUERY_SECONDS} seconds; another session may hold a lock on the "
                     "engine's tables (pg_stat_activity lists them), or the server is busy: "
                     "try again")
    except psycopg.Error as exc:
        if given_up.is_set():
            return fault(f"the database {variable} names took the connection and then stopped "
                         f"answering ({_DATABASE_SECONDS:g} seconds); try again, and look at "
                         "Postgres's log and at any proxy, pooler or VPN on the way to it")
        return fault(f"the engine's tables cannot be read ({reason(exc)}); check that "
                     f"{variable} names the role the engine runs as, and Postgres's log")
    finally:
        conn.close()
    return [Check(_DATABASE, PASSED, f"the database {variable} names answers"), *checks], record


@contextmanager
def _cut_off(conn: Any, seconds: float, given_up: threading.Event) -> Iterator[None]:
    """End `conn` when the body is not done after `seconds`, and set `given_up`: whatever it
    is waiting for then fails. The server's own limit on a statement does nothing for an
    answer that is lost on the way."""
    import psycopg

    def cut() -> None:
        given_up.set()
        with suppress(OSError, psycopg.Error), socket.socket(fileno=os.dup(conn.fileno())) as end:
            end.shutdown(socket.SHUT_RDWR)

    timer = threading.Timer(seconds, cut)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        timer.join()


def _examine(conn: Any, settings: Database, option: str, *,
             embeds: bool) -> tuple[list[Check], _Record | None]:
    """The extensions and the migrations of a database that answered, and its embedder
    record when both are in order and `embeds`. Raises `SchemaRefusal` for a database the
    engine must not work in, or in which this role could not install it: that is a fault of
    the database's own line. Reads only."""
    from kb_core.db import (
        ENGINE_EXTENSIONS,
        FIRST_MIGRATION,
        PUBLIC_SCHEMA,
        SchemaRefusal,
        administrator_extensions,
        check_schema,
        ensure_extensions,
        extension_schemas,
        install_refusal,
        pending_migrations,
        set_search_path,
    )
    from kb_core.knowledge_base import KnowledgeBase

    schema, by_hand = settings.schema_name, settings.migrate == "manual"
    integrated: SchemaRefusal | None = None
    try:
        if schema != PUBLIC_SCHEMA:
            set_search_path(conn, check_schema(conn, schema, mode=settings.mode))
        elif settings.mode == "integrated":
            ensure_extensions(conn, schema=schema, mode=settings.mode)    # only ever looks
    except SchemaRefusal as exc:
        if exc.kind != "extension-missing":
            raise
        integrated = exc
    pending = pending_migrations(conn, schema=schema)
    installed = FIRST_MIGRATION not in pending
    if not installed:
        refusal = install_refusal(conn, schema)
        if refusal is not None:
            raise refusal

    present = extension_schemas(conn)
    missing = [name for name in ENGINE_EXTENSIONS if name not in present]
    offered = {row["name"] for row in conn.execute(
        "SELECT name FROM pg_catalog.pg_available_extensions WHERE name = ANY(%s)",
        (list(ENGINE_EXTENSIONS),))}
    absent = [name for name in ENGINE_EXTENSIONS if name not in offered]
    builder = f"kb migrate{option}" if by_hand else f"kb serve{option}"

    if absent:
        packages = [package for package, holds in (
            ("pgvector", "vector" in absent),
            ("the postgresql-contrib package", {"ltree", "pg_trgm"} & set(absent))) if holds]
        extensions = Check(_EXTENSIONS, FAILED, f"the server does not have {', '.join(absent)}; "
                           f"install {' and '.join(packages)} on it", stops_serve=True)
    elif missing and installed:
        extensions = Check(
            _EXTENSIONS, FAILED, f"the engine in schema \"{schema}\" uses {', '.join(missing)}, "
            "which this database no longer has; the columns and indexes that used it went with "
            "it, and creating it again does not bring them back: restore the database from a "
            "backup, or start a new one", stops_serve=True)
    elif integrated is not None:
        extensions = Check(_EXTENSIONS, FAILED, str(integrated), stops_serve=True)
    elif missing:
        by_an_administrator = administrator_extensions(conn, schema)
        extensions = Check(
            _EXTENSIONS, SKIPPED, f"{', '.join(missing)}: not created yet; {builder} creates "
            "what is missing" + (
                ", but this role may not be allowed to create them all. If it is refused, or "
                f"to be sure, have an administrator run first: {by_an_administrator}"
                if by_an_administrator else ""))
    else:
        extensions = Check(_EXTENSIONS, PASSED, f"{', '.join(present)} are installed")

    record: _Record | None = None
    if extensions.status == FAILED:
        migrations = Check(_MIGRATIONS, SKIPPED, "needs the extensions")
    elif not installed:
        migrations = Check(_MIGRATIONS, SKIPPED, f"schema \"{schema}\" holds no engine yet; "
                           f"{builder} creates its tables")
        record = (None, False)
    elif pending:
        span = pending[0] if len(pending) == 1 else f"{pending[0]} to {pending[-1]}"
        migrations = Check(
            _MIGRATIONS, FAILED, f"the engine's tables in schema \"{schema}\" lack "
            f"{len(pending)} migration{'' if len(pending) == 1 else 's'} ({span}); "
            f"run kb migrate{option}", stops_serve=by_hand)
    else:
        migrations = Check(_MIGRATIONS, PASSED, f"schema \"{schema}\" is current")
        if embeds:
            record = KnowledgeBase.embedding_record(conn)
    return [extensions, migrations], record


# ---- the notes folder -----------------------------------------------------------------------

def _notes_folder(loaded: LoadedConfig) -> Check:
    """The vault of every enabled source the Obsidian connector serves, listed once as the
    connector would list it. The connectors and their options were validated with the
    config."""
    from kb_connectors.obsidian import ObsidianAdapter
    from kb_core.ingest.sources import resolve_connector, validate_options

    read, unread = [], []
    for spec in loaded.config.sources:
        if not spec.enabled:
            continue
        field = f"source.{spec.name}"
        connector = resolve_connector(spec.connector, field=field)
        if not issubclass(connector, ObsidianAdapter):
            continue
        options: Any = validate_options(connector, spec.options, field=field)
        try:
            with os.scandir(options.vault):
                read.append(options.vault)
        except OSError as exc:
            unread.append(f"{options.vault} of the source \"{spec.name}\" cannot be read "
                          f"({exc.strerror or type(exc).__name__}); correct vault in its "
                          "options, or let this user read the folder")
    if unread:
        return Check(_NOTES, FAILED, "; ".join(unread))
    if not read:
        return Check(_NOTES, SKIPPED, "no enabled source reads a folder of notes")
    return Check(_NOTES, PASSED, ", ".join(read))


# ---- the embedder ---------------------------------------------------------------------------

def _embedder(loaded: LoadedConfig, env: Mapping[str, str], embedder: EmbedderConfig | None,
              record: _Record | None) -> Check:
    """One embed, and the comparison with what the database records.

    The comparison comes first whenever the embedder's identity is known without asking it,
    as every embed of the engine's does: a database that refuses this embedder is not mended
    by starting it. The local server's model is known only from its answer."""
    from ego_os import serve
    from kb_core.embedding import embedding_refusal
    from kb_core.engine import engine_env
    from kb_core.inference_probe import embed_probe

    if not loaded.config.embedding.enabled:
        return Check(_EMBEDDER, SKIPPED, "[embedding] enabled is false; search is by words")
    if embedder is None:
        return Check(_EMBEDDER, SKIPPED, "needs the inference routing")
    view = engine_env(loaded.config, env)
    try:
        serve.check_embedder_key(embedder, view)
    except serve.ServeRefusal as exc:
        return Check(_EMBEDDER, FAILED, f"{exc}; set it where the kb commands run",
                     stops_serve=True)

    def refusal(reported: str | None) -> str | None:
        identity = embedder.identity(reported)
        if record is None or identity is None:
            return None
        stored, held = record
        return embedding_refusal(identity, stored, held=held)

    mismatch = refusal(None)
    if mismatch is not None:
        return Check(_EMBEDDER, FAILED, mismatch)
    probe = embed_probe(embedder, view, timeout=_EMBED_SECONDS)
    if probe.failure is not None:
        # Only a remote embedder that rejects the embed keeps `kb serve` from starting.
        return Check(_EMBEDDER, FAILED, f"{probe.failure}; {_embedder_fix(embedder, probe)}",
                     stops_serve=probe.refusal is not None and embedder.provider != "local")
    mismatch = refusal(probe.model)
    if mismatch is not None:
        return Check(_EMBEDDER, FAILED, mismatch)

    if record is None:
        whose = "whether the database's vectors are its own needs the checks above"
    elif record == (None, False):
        whose = "the database holds no vectors yet"
    else:
        whose = "the database's vectors are its own"
    return Check(_EMBEDDER, PASSED, f"{probe.target} embeds with {probe.model}, "
                 f"{embedder.dimensions} wide; {whose}")


def _embedder_fix(embedder: EmbedderConfig, probe: EmbedProbe) -> str:
    """What to do about an embedder that gave no usable vector."""
    from ego_os.serve import MCP_HOSTS
    from kb_core.inference_routing import EMBED_DIMENSIONS

    if embedder.provider == "local":
        if not probe.answered:
            return "start the inference server, or correct KB_INFERENCE_URL"
        if probe.status in (401, 403):
            return "set KB_INFERENCE_TOKEN to the inference server's token"
        return "look at the inference server's log, and check KB_INFERENCE_URL"
    address = urlsplit(embedder.url or "")
    ollama = address.hostname in MCP_HOSTS and address.port == _OLLAMA_PORT
    if not probe.answered:
        return ("start it with ollama serve" if ollama
                else "start it, or correct its url in the inference routing file")
    pull = f"ollama pull {shlex.quote(embedder.model or '')}"
    if probe.status == 404 and ollama:
        if not address.path.rstrip("/").endswith("/v1"):
            return "end its url in the inference routing file in /v1, where Ollama embeds"
        return f"fetch the model with {pull}"
    if probe.status in (401, 403):
        return ("name its key with api_key in the inference routing file"
                if embedder.api_key is None else f"correct the key in {embedder.api_key.env_name}")
    if probe.status == 404 and embedder.api_key is None:
        # `kb init --embed ollama --url` puts an Ollama at any address, and writes no key.
        return (f"if this is Ollama, fetch the model there with {pull}; otherwise correct the "
                "url or the model in the inference routing file")
    if probe.status in (400, 404):
        return "correct the url or the model in the inference routing file"
    if probe.refusal is not None:
        return f"choose a model whose vectors are {EMBED_DIMENSIONS} wide"
    return "look at the endpoint's own log, and try again"


# ---- the MCP listener -----------------------------------------------------------------------

def _listener(loaded: LoadedConfig, env: Mapping[str, str], option: str, *,
              stops: bool) -> Check:
    """Whether the listener of the config's `[mcp]` table answers as the engine's own.
    `stops` is whether something found above keeps `kb serve` from starting."""
    import anyio

    from ego_os import serve
    from ego_os.attach import listener_url
    from kb_core import extras

    settings = loaded.config.mcp
    try:
        serve.check_listener_host(settings.host)
    except serve.ServeRefusal as exc:
        return Check(_LISTENER, FAILED, str(exc))
    url = listener_url(settings.host, settings.port)
    found = anyio.run(_initialize, url)
    if found == "engine":
        return Check(_LISTENER, PASSED, f"an ego-OS engine answers at {url}")
    if found == "other":
        return Check(_LISTENER, FAILED, f"what answers at {url} is not the engine's MCP "
                     "listener; stop that program, or set another port under [mcp]")
    if found == "mute":
        return Check(_LISTENER, FAILED, f"what listens at {url} gave no answer within "
                     f"{_LISTENER_SECONDS:g} seconds; restart kb serve, or stop the other "
                     "program that holds the port")
    if stops:
        return Check(_LISTENER, SKIPPED, f"nothing listens at {url}, and kb serve does not "
                     "start before what is reported above is mended")
    if extras.missing("server", "kb_mcp", "mcp"):
        return Check(_LISTENER, SKIPPED, f"nothing listens at {url}; "
                     + extras.message("server", "the listener"))
    config = loaded.config
    services = serve.drop_model_services(
        serve.with_http(serve.SERVICES, only=None, excluded=None, enabled=config.http.enabled),
        only=None, llm_passes=config.enrichment.llm_passes)
    try:
        serve.start_up_checks(loaded, services, env)
    except serve.ServeRefusal as exc:
        return Check(_LISTENER, FAILED, f"nothing listens at {url}, and kb serve{option} would "
                     f"not start: {exc}")
    return Check(_LISTENER, FAILED, f"nothing listens at {url}; start it with kb serve{option}")


async def _initialize(url: str) -> str:
    """Send one MCP `initialize` to `url` and say who answered: `engine`, `other` (anything
    else that did), `mute` (it took the connection and gave no answer in time) or `nobody`.

    The time limit is on the whole exchange, so a program that sends a byte now and then
    cannot hold it. A session the server opened for this is ended. No proxy is used: the
    address is this machine's."""
    import anyio
    import httpx

    session: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=_LISTENER_SECONDS, trust_env=False) as client:
        try:
            with anyio.fail_after(_LISTENER_SECONDS):
                async with client.stream("POST", url, json=_INITIALIZE, headers={
                        "Accept": "application/json, text/event-stream"}) as reply:
                    if "mcp-session-id" in reply.headers:
                        session["Mcp-Session-Id"] = reply.headers["mcp-session-id"]
                    answer = b""
                    async for part in reply.aiter_bytes():
                        answer += part
                        if _is_the_engine(answer):
                            return "engine"
                        if len(answer) > _ANSWER_BYTES:
                            break
                    return "other"
        except httpx.ConnectError:
            return "nobody"
        except (TimeoutError, httpx.TimeoutException):
            return "mute"
        except httpx.HTTPError:
            return "other"                          # it took the connection and spoke no HTTP
        finally:
            if session:
                with anyio.move_on_after(_LISTENER_SECONDS):
                    try:
                        await client.delete(url, headers=session)
                    except httpx.HTTPError:
                        pass                        # the server ends an idle session itself


_INITIALIZE = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {"protocolVersion": "2025-03-26", "capabilities": {},
               "clientInfo": {"name": "kb-doctor", "version": "0"}}}


def _is_the_engine(answer: bytes) -> bool:
    """Whether `answer`, a JSON body or the event stream so far, holds the engine's reply to
    `initialize`."""
    for line in answer.decode("utf-8", errors="replace").splitlines():
        try:
            message = json.loads(line.removeprefix("data:"))
            if message["result"]["serverInfo"]["name"] == MCP_SERVER_NAME:
                return True
        except (ValueError, LookupError, TypeError):
            continue                                # another line of the stream, or not MCP
    return False
