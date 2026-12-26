"""Connection pool helper and a minimal ordered-SQL migration runner.

This module is also the only place a database connection is opened: a pool through
`open_pool`, a single connection through `connect` (or `connect_async` for a listener), so
that an engine which keeps its tables in a schema of its own has one place that puts a
connection on that schema's search path, after one start-up check (`check_schema`). A
connection somebody else opened and put on that path gets the same check, and its own path
is examined too (`require_engine_connection`).
"""

import os
import re
from collections.abc import Sequence
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.rows import dict_row, tuple_row
from psycopg_pool import ConnectionPool

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_DEFAULT_SIZE = 4          # psycopg_pool's default min_size (and so the default max_size)
POOL_MIN_ENV = "KB_POOL_MIN_SIZE"


def _env_min_size() -> "int | None":
    """KB_POOL_MIN_SIZE as a non-negative int, None when unset/empty. kb-svc.sh pins it to 1
    for tenant daemons: four daemons x a floor of 4 per tenant was the
    dominant term in the max_connections arithmetic."""
    raw = os.environ.get(POOL_MIN_ENV, "").strip()
    if not raw:
        return None
    if not raw.isdigit():
        raise ValueError(f"{POOL_MIN_ENV} must be a non-negative integer, got {raw!r}")
    return int(raw)


# --- an engine schema --------------------------------------------------------------
# The engine's tables may live in a schema of their own, inside a database a host
# application also uses. Its SQL names tables unqualified, so what keeps `nodes` meaning the
# engine's `nodes` is the connection's search path, and what keeps an unqualified name from
# ever landing on a host table is the check below. `public` is not "a schema like any
# other" here: it is the switch for an install that predates all of this, and it means
# "change nothing".
ENGINE_EXTENSIONS: tuple[str, ...] = ("ltree", "vector", "pg_trgm")
PUBLIC_SCHEMA = "public"       # an install that predates schemas; means "change nothing"
EXTENSION_SCHEMA = "public"    # where a missing extension goes when no installed one says otherwise
FIRST_MIGRATION = "0001_init"  # the version that marks a schema_migrations table as the engine's
_MODES = ("managed", "integrated")


class SchemaRefusal(RuntimeError):
    """Why the engine will not start in this database, with the fix.

    `kind` is one of "extension-missing", "legacy-install", "two-installs",
    "install-elsewhere", "host-relations", "schema-usage", "schema-missing",
    "path-not-set" and "migrations-pending" (the subclass `MigrationsPending`); `fix` is
    the SQL to run, the setting to change or the command to run.
    The message is the problem, a newline, then the fix: complete guidance for the operator
    whose daemon just stopped with it. It never carries a credential or the DSN.

    Not a config error: it is about the state of the database, not the spelling of a field.
    """

    def __init__(self, kind: str, problem: str, fix: str) -> None:
        # All three go to RuntimeError so the exception survives a pickle round trip (which
        # rebuilds it from `args`); __str__ gives the message a log line should carry.
        super().__init__(kind, problem, fix)
        self.kind = kind
        self.problem = problem
        self.fix = fix

    def __str__(self) -> str:
        return f"{self.problem}\n{self.fix}"


class MigrationsPending(SchemaRefusal):
    """The engine's tables lack migrations and this install applies them by hand
    (`[database] migrate = "manual"`), so the process that found it did not start.

    `pending` is every missing version, in the order `migrate` would apply them, and
    `schema` is the schema the engine keeps its tables in. Unlike the other refusals the
    message is one line, the problem and then the command to run: it is what a daemon
    prints as it stops, once per restart. It never carries a credential or the DSN."""

    def __init__(self, pending: Sequence[str], schema: str) -> None:
        versions = tuple(pending)
        count = (f"{len(versions)} migration" if len(versions) == 1
                 else f"{len(versions)} migrations")
        super().__init__(
            "migrations-pending",
            f'[database] migrate is "manual" and the engine\'s tables in schema '
            f'"{schema}" lack {count}: {", ".join(versions)}; nothing was applied',
            "run kb migrate")
        # What a pickle round trip rebuilds the exception from: this class's own
        # arguments, not the three the base class was given.
        self.args = (versions, schema)
        self.pending = versions
        self.schema = schema

    def __str__(self) -> str:
        return f"{self.problem}; {self.fix}"


def extension_schemas(conn: psycopg.Connection) -> dict[str, str]:
    """`{extension name: schema}` for those of ENGINE_EXTENSIONS that are installed, in
    ENGINE_EXTENSIONS order. An extension's types and operators live in one schema, and
    that schema has to be on the search path for a `vector` column or `<@` to resolve."""
    with conn.cursor(row_factory=tuple_row) as cur:
        found = dict(cur.execute(
            "SELECT e.extname, n.nspname FROM pg_catalog.pg_extension e "
            "JOIN pg_catalog.pg_namespace n ON n.oid = e.extnamespace "
            "WHERE e.extname = ANY(%s)", (list(ENGINE_EXTENSIONS),)).fetchall())
    return {name: found[name] for name in ENGINE_EXTENSIONS if name in found}


def extension_target(installed: "dict[str, str]", schema: str) -> str:
    """The schema a missing extension belongs in, for an engine in `schema`, given where the
    installed ones live (`extension_schemas`).

    Beside the installed ones, when they all share one schema that is not the engine's. An
    administrator gives the extensions a schema of their own exactly when `public` holds
    tables the engine's role can reach, so sending a forgotten one to `public` would trade
    this refusal for the next: `public` would join the search path and the host's tables
    with it. `public` when none is installed, or when they are spread over several schemas
    and so name no one place. Never the engine's own schema."""
    homes = set(installed.values())
    if len(homes) == 1:
        (home,) = homes
        if home not in (schema, "pg_catalog"):
            return home
    return EXTENSION_SCHEMA


def _holds_install(conn: psycopg.Connection, schema: str) -> bool:
    """True when `schema` holds an engine install (its migrations table records the first
    migration).

    The catalog is asked first, and the table is read only when it is an ordinary table
    with a `version` column that this role may select from. A host application may own a
    table of the same name: one the role holds no privilege on must never be selected from
    (the read would fail, and reading a host's table is the thing the start-up check exists
    to prevent), and one of another shape is plainly not the engine's."""
    with conn.cursor(row_factory=tuple_row) as cur:
        row = cur.execute(
            "SELECT has_schema_privilege(n.oid, 'USAGE') "
            "       AND has_table_privilege(c.oid, 'SELECT'), "
            "       EXISTS (SELECT 1 FROM pg_catalog.pg_attribute a "
            "               WHERE a.attrelid = c.oid AND a.attname = 'version' "
            "                 AND a.attnum > 0 AND NOT a.attisdropped) "
            "FROM pg_catalog.pg_class c "
            "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = %s AND c.relname = 'schema_migrations' "
            "  AND c.relkind IN ('r', 'p')", (schema,)).fetchone()
        if row is None or not (row[0] and row[1]):
            return False
        # The cast makes a host column of another type harmless.
        return cur.execute(
            sql.SQL("SELECT 1 FROM {} WHERE version::text = %s LIMIT 1").format(
                sql.Identifier(schema, "schema_migrations")),
            (FIRST_MIGRATION,)).fetchone() is not None


def _legacy_install_in_public(conn: psycopg.Connection) -> bool:
    """True when `public` already holds an engine install: `_holds_install`, with its
    catalog-first rule, asked about `public`."""
    return _holds_install(conn, PUBLIC_SCHEMA)


def _install_in_another_schema(conn: psycopg.Connection, *,
                               exclude: "str | None" = None) -> "str | None":
    """The first schema, by name, that holds an engine install, or None.

    For the first migrate of an install, which has just found no version table of its own
    (or one that does not record the first migration): an install found here is therefore
    one in a schema some other process was configured to use. Every schema but the server's
    own and `exclude` (the configured engine schema, when it is not `public`) is a
    candidate, and each is judged by `_holds_install`, so a host's table of the same name
    is read only under that rule. A boot in `public` excludes nothing, exactly as before
    this took the argument."""
    with conn.cursor(row_factory=tuple_row) as cur:
        candidates = [name for (name,) in cur.execute(
            "SELECT n.nspname FROM pg_catalog.pg_class c "
            "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
            "WHERE c.relname = 'schema_migrations' AND c.relkind IN ('r', 'p') "
            "  AND n.nspname <> 'information_schema' AND n.nspname !~ '^pg_' "
            "ORDER BY 1").fetchall()]
    for name in candidates:
        if name == exclude:
            continue
        if _holds_install(conn, name):
            return name
    return None


def _reachable_host_relations(conn: psycopg.Connection,
                              schemas: Sequence[str]) -> list[tuple[str, str]]:
    """`(schema, name)` of every table-like relation in `schemas` that the current role owns
    or holds any privilege on, and that does not belong to an extension.

    Those are the relations an unqualified name could silently resolve to when the engine
    schema does not have it (a table a migration has not created yet, a typo). A relation
    the role can do nothing with is harmless: reaching it is an error, not a wrong answer.
    An extension's own relations (a statistics view everyone may read) are not a host's
    tables. A superuser owns everything, so it is refused wherever a host table exists."""
    if not schemas:
        return []
    with conn.cursor(row_factory=tuple_row) as cur:
        return cur.execute(
            "SELECT n.nspname, c.relname "
            "FROM pg_catalog.pg_class c "
            "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = ANY(%s) AND c.relkind IN ('r', 'p', 'v', 'm', 'f') "
            "  AND NOT EXISTS (SELECT 1 FROM pg_catalog.pg_depend d "
            "                  WHERE d.classid = 'pg_catalog.pg_class'::regclass "
            "                    AND d.objid = c.oid AND d.deptype = 'e') "
            "  AND (pg_has_role(c.relowner, 'USAGE') "
            "       OR has_table_privilege(c.oid, "
            "              'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER') "
            "       OR has_any_column_privilege(c.oid, 'SELECT,INSERT,UPDATE,REFERENCES')) "
            "ORDER BY 1, 2", (list(schemas),)).fetchall()


def check_schema(conn: psycopg.Connection, schema: str, *,
                 mode: str = "managed") -> tuple[str, ...]:
    """The start-up check for an engine schema other than `public`. Returns the search path
    the engine's connections must use, or raises `SchemaRefusal` with the fix.

    It writes nothing and, with one guarded exception (`_holds_install`), reads only the
    catalog. In order:

    1. An engine install already in `public` is refused first, so that the operator of an
       existing install is told to keep `schema = "public"` and not to create a role. When
       the configured schema holds an install as well, the refusal names both and does not
       say to switch: the one in `public` is then most likely a stray, built by a process
       that was started without the config, and switching would leave the data behind.
    2. The three extensions. `integrated` refuses a missing one with the SQL an
       administrator runs. `managed` expects a missing one where `migrate` will create it
       (`extension_target`: beside the installed ones when they share a schema, else
       `public`), so that schema joins the path. The path is the engine schema followed by
       the schemas the extensions really live in: `public` is never assumed.
    3. Nothing of the host's may be reachable on that path: every schema after the first
       must hold no table-like relation this role owns or has a privilege on.
    4. The role must have USAGE on every schema of that path that exists, the engine
       schema included (`schema-usage`, with the GRANT). Postgres silently skips a schema
       the role may not use, so without this a process that never migrates would open
       and then fail on its first table or `vector` with a driver error. It comes after
       step 3 because a role that reaches host tables is refused whatever else is true,
       and the fix for that one (a dedicated role) is the one to read first.

    Called with `public` it raises ValueError: an install in `public` must never run this
    check, and no caller may come to depend on it doing so.
    """
    if schema == PUBLIC_SCHEMA:
        raise ValueError("check_schema is for a schema other than 'public'; an install in "
                         "'public' is never checked and its search path is never set")
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")

    if _legacy_install_in_public(conn):
        if _holds_install(conn, schema):
            quoted = sql.Identifier(schema).as_string(conn)
            raise SchemaRefusal(
                "two-installs",
                f'This database holds two engine installs: one in schema "public" and one '
                f'in the configured schema "{schema}" (the schema_migrations table of each '
                f'records {FIRST_MIGRATION}). The one in "public" was most likely built by a '
                f'process that was started without KB_CONFIG, which runs as an install in '
                f'"public" and migrates there.',
                f'Do not change [database] schema because of this message: the engine '
                f'cannot tell which install holds your data. Compare them (SELECT count(*) '
                f'FROM public.nodes; SELECT count(*) FROM {quoted}.nodes;), start every '
                f'process, MCP client launch configs included, with the KB_CONFIG that '
                f'names this kb.toml, and have an administrator remove the install you do '
                f'not want. The engine never drops one.')
        raise SchemaRefusal(
            "legacy-install",
            f'This database already holds an engine install in schema "public" (its '
            f'public.schema_migrations records {FIRST_MIGRATION}), so the engine will not '
            f'start a second one in schema "{schema}".',
            'Set schema = "public" under [database] in kb.toml.')

    installed = extension_schemas(conn)
    missing = [name for name in ENGINE_EXTENSIONS if name not in installed]
    target = extension_target(installed, schema)
    if missing and mode == "integrated":
        raise _integrated_extension_refusal(conn, schema, missing, target)
    path = [schema]
    for home in installed.values():
        # pg_catalog is searched implicitly, before everything else; naming it in the tail
        # would move it behind the engine schema.
        if home not in path and home != "pg_catalog":
            path.append(home)
    if missing and target not in path:
        path.append(target)

    reachable = _reachable_host_relations(conn, path[1:])
    if reachable:
        named = ", ".join(f"{s}.{r}" for s, r in reachable[:5])
        more = f" and {len(reachable) - 5} more" if len(reachable) > 5 else ""
        raise SchemaRefusal(
            "host-relations",
            f'The search path of an engine in schema "{schema}" would also reach relations '
            f"that are not the engine's and that this role owns or holds a privilege on: "
            f'{named}{more}. A name the engine schema does not have would resolve to one '
            f'of them.',
            f'Connect as a dedicated role that owns only schema "{schema}", or install the '
            f'extensions in a schema that holds no other tables.')

    unusable = _schemas_without_usage(conn, path)
    if unusable:
        role = sql.Identifier(_current_user(conn)).as_string(conn)
        plural = "s" if len(unusable) > 1 else ""
        named = ", ".join(f'"{name}"' for name in unusable)
        raise SchemaRefusal(
            "schema-usage",
            f'The role this engine connects as has no USAGE on schema{plural} {named}, '
            f'which the search path of an engine in schema "{schema}" needs: nothing in '
            f'such a schema resolves for it. Have an administrator run:',
            "\n".join(
                f"GRANT {'USAGE, CREATE' if name == schema else 'USAGE'} ON SCHEMA "
                f"{sql.Identifier(name).as_string(conn)} TO {role};" for name in unusable))
    return tuple(path)


def _current_user(conn: psycopg.Connection) -> str:
    with conn.cursor(row_factory=tuple_row) as cur:
        return cur.execute("SELECT current_user").fetchone()[0]


def _schemas_without_usage(conn: psycopg.Connection, schemas: Sequence[str]) -> list[str]:
    """Those of `schemas` that exist and that the current role has no USAGE on, in the
    order given. Asked by oid, because `has_schema_privilege` raises for a name that does
    not exist; one that does not exist yet (the engine schema before `ensure_schema`
    creates it, owned by this role) is not this check's business."""
    with conn.cursor(row_factory=tuple_row) as cur:
        lacking = {name for (name,) in cur.execute(
            "SELECT n.nspname FROM pg_catalog.pg_namespace n "
            "WHERE n.nspname = ANY(%s) AND NOT has_schema_privilege(n.oid, 'USAGE')",
            (list(schemas),)).fetchall()}
    return [name for name in schemas if name in lacking]


def set_search_path(conn: psycopg.Connection, path: Sequence[str]) -> None:
    """Put `conn` on `path` for the rest of its session. The caller commits: a session
    setting made inside a transaction that rolls back is undone with it.

    Done with `set_config`, never through the connection's `options`: a caller's own
    options (a read-only guard, say) must survive, and the conninfo must stay the caller's
    string, which other code keys on."""
    value = ", ".join(sql.Identifier(name).as_string(conn) for name in path)
    with conn.cursor(row_factory=tuple_row) as cur:
        cur.execute("SELECT set_config('search_path', %s, false)", (value,))


def require_engine_path(conn: psycopg.Connection, schema: str) -> None:
    """Raise `SchemaRefusal("path-not-set")` unless the first schema on `conn`'s search
    path is `schema`. For code handed a connection it did not open: on a plain connection
    its unqualified statements would run against whatever schema comes first. It looks at
    that first schema and nothing else, so it is one step of the check such a connection
    gets (`require_engine_connection`), never the whole of it."""
    with conn.cursor(row_factory=tuple_row) as cur:
        first = cur.execute("SELECT (string_to_array(current_setting('search_path'), ','))[1]"
                            ).fetchone()[0]
    if (first or "").strip(' "') != schema:
        raise SchemaRefusal(
            "path-not-set",
            f'This connection is not on the search path of the engine schema "{schema}", so '
            f'its statements would run against another schema.',
            f'Open the connection with kb_core.db.connect(..., schema="{schema}") or '
            f'through Engine.open.')


def _searched_schemas(conn: psycopg.Connection) -> list[str]:
    """The schemas `conn` really searches for an unqualified name, in order: its search
    path with `"$user"` resolved, less any schema that does not exist or that the role has
    no USAGE on. The server's own (`pg_catalog`, a temporary schema) are left out: they are
    searched whatever the path says, and they are not a host's."""
    with conn.cursor(row_factory=tuple_row) as cur:
        return [name for name in cur.execute("SELECT current_schemas(false)").fetchone()[0]
                if not name.startswith("pg_")]


def require_engine_connection(conn: psycopg.Connection, schema: str, *,
                              mode: str = "managed") -> None:
    """The start-up check for a connection the engine did not open: one borrowed from a
    pool it was handed, or one given to `migrate`. Raises `SchemaRefusal` unless a
    connection the engine opened itself could stand in its place. Like `check_schema` it
    writes nothing, so the connection is checked and never reconfigured.

    Whoever opened the connection put it on a path by hand, and a path that merely starts
    with the engine schema says nothing about the rest of the database. In order:

    1. The database must pass `check_schema`, with its refusals: an engine install already
       in `public`, a missing extension in `integrated` mode, a host relation within reach
       of the path the engine would use, a schema of that path the role has no USAGE on.
    2. The first schema on the connection's path must be the engine's
       (`require_engine_path`).
    3. The connection must search every other schema of the path `check_schema` returned,
       which are the ones the extensions live in or will be created in. Otherwise a
       `vector` column or an `ltree` operator does not resolve and the migration files stop
       half-way on a driver error (`path-not-set`, naming the path to use).
    4. Any further schema the connection searches must hold nothing of the host's that the
       role can reach (`host-relations`): a host that left its own schema on the path has
       put its tables one missing name away from every statement the engine runs.

    Steps 3 and 4 read the path the connection really has (`_searched_schemas`), not the
    one the engine would have set.
    """
    expected = check_schema(conn, schema, mode=mode)
    require_engine_path(conn, schema)
    searched = _searched_schemas(conn)
    wanted = ", ".join(sql.Identifier(name).as_string(conn) for name in expected)
    unsearched = [name for name in expected[1:] if name not in searched]
    if unsearched:
        plural = "s" if len(unsearched) > 1 else ""
        named = ", ".join(f'"{name}"' for name in unsearched)
        raise SchemaRefusal(
            "path-not-set",
            f'This connection is on the engine schema "{schema}" but does not search '
            f'schema{plural} {named}, where the extensions the engine uses live or will be '
            f'created (ltree, vector, pg_trgm): their types and operators would not '
            f'resolve.',
            f'Put the connection on the search path {wanted}, as a role that has USAGE on '
            f'each of those schemas, or let Engine.open open the pool.')
    extra = [name for name in searched if name not in expected]
    reachable = _reachable_host_relations(conn, extra)
    if reachable:
        named = ", ".join(f"{s}.{r}" for s, r in reachable[:5])
        more = f" and {len(reachable) - 5} more" if len(reachable) > 5 else ""
        homes = ", ".join(f'"{name}"' for name in dict.fromkeys(s for s, _ in reachable))
        raise SchemaRefusal(
            "host-relations",
            f'This connection was put on the engine schema "{schema}" by its owner, and '
            f'its search path also names {homes}, where it reaches relations that are not '
            f"the engine's and that this role owns or holds a privilege on: {named}{more}. "
            f'A name the engine schema does not have would resolve to one of them.',
            f'Put the connection on the search path {wanted} and nothing else, or let '
            f'Engine.open open the pool.')


def connect(conninfo: str, *, schema: str = PUBLIC_SCHEMA, mode: str = "managed",
            **kwargs) -> psycopg.Connection:
    """One connection, on the engine schema's search path. `kwargs` go to `psycopg.connect`.

    With `schema="public"` this is `psycopg.connect(conninfo, **kwargs)` and nothing else.
    Otherwise the connection is checked (`check_schema`, which may raise `SchemaRefusal`),
    put on the path the check returned, and committed so the setting outlives any later
    rollback; a connection that fails either step is closed, not leaked."""
    if schema == PUBLIC_SCHEMA:
        return psycopg.connect(conninfo, **kwargs)
    conn = psycopg.connect(conninfo, **kwargs)
    try:
        set_search_path(conn, check_schema(conn, schema, mode=mode))
        if not conn.autocommit:
            conn.commit()
    except BaseException:
        conn.close()
        raise
    return conn


async def connect_async(conninfo: str, **kwargs) -> psycopg.AsyncConnection:
    """One async connection, opened here so that this module stays the only place that
    connects. It takes no schema: its callers listen for notifications, which are
    database-wide, and read no table."""
    return await psycopg.AsyncConnection.connect(conninfo, **kwargs)


def open_pool(conninfo: str, *, max_size: "int | None" = None,
              min_size: "int | None" = None, schema: str = PUBLIC_SCHEMA,
              mode: str = "managed") -> ConnectionPool:
    """A connection pool whose connections return dict rows; a `max_size` given without a
    `min_size` pulls `min_size` down to `min(4, max_size)`, since psycopg_pool rejects a
    ceiling below its default floor of 4.

    `max_size=None` is forwarded verbatim and is ConnectionPool's own default, which
    psycopg_pool resolves to `min_size` (`BasePool._check_size`: "if max_size is
    None: max_size = min_size") -- i.e. 4. So this keyword is strictly
    additive: every caller that does not pass it keeps the pool it already had.

    Pass a ceiling when the caller can have several blocking reads genuinely in
    flight at once. KB_MCP does, as of the async-tool conversion: before it, FastMCP
    ran every sync tool body inline on the event loop, so tool calls were serialised
    and pool concurrency was never exercised beyond one connection. After it, tool
    bodies run in worker threads and a `cluster-crawl` holds ONE connection pinned in
    REPEATABLE READ (`KnowledgeBase.read_snapshot`) for its whole duration, so the
    pool -- not the event loop -- is the concurrency limit.

    On exhaustion `pool.connection()` BLOCKS, it does not fail fast: `getconn` waits
    up to `timeout` (default 30.0 s) and then raises
    `psycopg_pool.PoolTimeout("couldn't get a connection after 30.00 sec")`
    (`ConnectionPool.getconn`). `max_waiting` defaults to 0, which means *unbounded*
    waiters (`ConnectionPool._get_ready_connection` only raises `TooManyRequests` when
    `max_waiting` is truthy), so nothing is rejected up front -- callers queue, and
    each one's wait is bounded by that 30 s.

    KB_POOL_MIN_SIZE (env), when set and no `min_size` is passed, lowers the idle floor
    without moving the ceiling (clamped to it). Unset -- the owner's case -- changes nothing.

    Every checkout is pinged (`check=ConnectionPool.check_connection`, one round trip) and
    a dead connection is replaced, not handed out. Without it a Postgres restart left
    every idle pooled connection dead: a database container recreate once gave the
    dashboard 500s and then 30 s PoolTimeouts on every request until it was restarted.

    `schema` and `mode` are for an engine that keeps its tables in a schema of its own.
    `schema="public"` (the default) changes nothing: the same pool as ever, no check, no
    search path. For any other schema one short connection is opened first and
    `check_schema` runs on it: it refuses (`SchemaRefusal`) an engine install already in
    `public`, a missing extension in `integrated` mode, a path on which a host table is
    reachable, and a schema of that path the role has no USAGE on. That happens here,
    before the pool exists, because the pool fills in background threads and a refusal
    raised there would be a silent retry loop. For the
    same reason an unreachable database raises `psycopg.OperationalError` from this call,
    where a `public` pool still reports it on first use. The path the check returned is
    then fixed for the pool's life: every new connection is put on it, and committed, in
    the pool's configure step. It is never passed as connection `options`, so a caller's
    own options survive and `pool.conninfo` stays the caller's string.
    """
    if min_size is None:
        floor = _env_min_size()
        if floor is not None:
            # KB_POOL_MIN_SIZE lowers the idle floor only: the ceiling stays what this
            # caller had (its max_size, else psycopg_pool's default of 4).
            max_size = max_size if max_size is not None else _DEFAULT_SIZE
            min_size = min(floor, max_size)
    if min_size is None and max_size is not None:
        min_size = min(_DEFAULT_SIZE, max_size)
    # Both None: forward nothing extra, so psycopg_pool's own defaults apply unchanged.
    sizing = {} if min_size is None else {"min_size": min_size}
    if schema == PUBLIC_SCHEMA:
        return ConnectionPool(conninfo, kwargs={"row_factory": dict_row},
                              max_size=max_size, open=True,
                              check=ConnectionPool.check_connection, **sizing)
    with psycopg.connect(conninfo) as probe:
        path = check_schema(probe, schema, mode=mode)

    def on_engine_path(conn: psycopg.Connection) -> None:
        set_search_path(conn, path)
        # Load-bearing: without it the setting belongs to an open transaction, which the
        # pool would discard the connection for and which a rollback would undo.
        conn.commit()

    return ConnectionPool(conninfo, kwargs={"row_factory": dict_row},
                          max_size=max_size, open=True, configure=on_engine_path,
                          check=ConnectionPool.check_connection, **sizing)


# --- test-database guard ------------------------------------------------------------
# The suites' fixtures TRUNCATE their database. A DSN is accepted only if its database
# name says it is disposable: a `test` token (kb_mcp_test, kb_mcp_test_retrieval, the
# `_b` / `2` second databases, CI's kb_mcp_test) or kb-publish verify's kb_verify[_x].
_DISPOSABLE_DB = re.compile(r"(?:^|_)test(?:_|\d|$)|^kb_verify(?:_[a-z0-9_]+)?$")
TEST_DB_GUARD_OVERRIDE = "KB_TEST_ALLOW_ANY_DATABASE"


def _db_identity(url: str) -> "tuple[str, str, str]":
    from psycopg.conninfo import conninfo_to_dict
    info = conninfo_to_dict(url)
    host = (info.get("host") or "localhost").lower()
    host = "127.0.0.1" if host in ("localhost", "::1") else host
    return host, str(info.get("port") or "5432"), info.get("dbname") or ""


def disposable_db_refusal(url: str, env: "dict | None" = None) -> "str | None":
    """Why `url` must not be handed to a test fixture that TRUNCATEs, or None if it may.

    Refuses a database whose name doesn't mark it as a test database, and one that is
    the same database as KB_DATABASE_URL (the live KB). KB_TEST_ALLOW_ANY_DATABASE=1 is the
    explicit opt-in for a scratch database named otherwise."""
    env = os.environ if env is None else env
    if (env.get(TEST_DB_GUARD_OVERRIDE) or "").strip().lower() in ("1", "true", "yes", "on"):
        return None
    try:
        ident = _db_identity(url)
    except Exception as exc:
        return f"cannot parse the test DSN ({type(exc).__name__}): refusing to TRUNCATE it"
    name = ident[2]
    if not _DISPOSABLE_DB.search(name):
        return (f"refusing to run the test suite against database {name or '<none>'!r}: "
                "the fixtures TRUNCATE it, and its name doesn't mark it as a test "
                "database (it must contain a `test` token, e.g. kb_mcp_test). Point "
                f"KB_TEST_DATABASE_URL at a disposable database, or set "
                f"{TEST_DB_GUARD_OVERRIDE}=1 if this one really is scratch.")
    live = env.get("KB_DATABASE_URL")
    if live:
        try:
            same = _db_identity(live) == ident
        except Exception:
            same = False
        if same:
            return (f"refusing to run the test suite against {name!r}: it is the database "
                    "KB_DATABASE_URL points at (your live KB), and the fixtures TRUNCATE it.")
    return None


# --- migrations ---------------------------------------------------------------------
# Before the first migration file runs, the engine's schema has to exist and the three
# extensions have to exist OUTSIDE it. The files themselves name no schema: they create
# whatever they create in the first schema of the connection's search path, and their own
# `CREATE EXTENSION IF NOT EXISTS` lines would do the same. So the extensions are settled
# here first, and those lines find them already installed.

def ensure_schema(conn: psycopg.Connection, schema: str) -> bool:
    """Create the engine's schema when it does not exist. True when this call created it.

    A catalog probe, then a plain `CREATE SCHEMA`. Never `IF NOT EXISTS`: that form needs
    CREATE on the database even when the schema is already there, and the dedicated role an
    administrator made the schema for holds no such privilege. A role that may not create
    it is refused (`SchemaRefusal("schema-missing")`) with the statement an administrator
    runs. The attempt is its own (sub)transaction, so the caller's stays usable."""
    with conn.cursor(row_factory=tuple_row) as cur:
        if cur.execute("SELECT 1 FROM pg_catalog.pg_namespace WHERE nspname = %s",
                       (schema,)).fetchone() is not None:
            return False
        role = cur.execute("SELECT current_user").fetchone()[0]
    name = sql.Identifier(schema)
    try:
        with conn.transaction():
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(name))
    except psycopg.errors.InsufficientPrivilege as exc:
        raise _schema_missing_refusal(conn, schema, role) from exc
    return True


def _schema_missing_refusal(conn: psycopg.Connection, schema: str, role: str) -> SchemaRefusal:
    """The refusal for a schema that is not there and that `role` may not create, with the
    statement an administrator runs."""
    return SchemaRefusal(
        "schema-missing",
        f'The engine schema "{schema}" does not exist and the role "{role}" may not '
        f'create a schema in this database. Have an administrator run:',
        f"CREATE SCHEMA {sql.Identifier(schema).as_string(conn)} "
        f"AUTHORIZATION {sql.Identifier(role).as_string(conn)};")


def install_refusal(conn: psycopg.Connection, schema: str) -> "SchemaRefusal | None":
    """Why the role `conn` connects as could not build the engine in `schema`, or None.

    For a database that holds no install yet, and for a caller that must not find out by
    trying: the privileges are read from the catalog and nothing is written. A schema that
    does not exist needs CREATE on the database, one that does needs CREATE on it. The
    extensions are not judged: who may create one is each server's own rule."""
    with conn.cursor(row_factory=tuple_row) as cur:
        role, may_create_schema = cur.execute(
            "SELECT current_user, has_database_privilege(current_database(), 'CREATE')"
        ).fetchone()
        found = cur.execute(
            "SELECT has_schema_privilege(n.oid, 'CREATE') FROM pg_catalog.pg_namespace n "
            "WHERE n.nspname = %s", (schema,)).fetchone()
    if found is None:
        return None if may_create_schema else _schema_missing_refusal(conn, schema, role)
    if found[0]:
        return None
    return SchemaRefusal(
        "schema-usage",
        f'The role "{role}" may not create the engine\'s tables in schema "{schema}". Have '
        f'an administrator run:',
        f"GRANT USAGE, CREATE ON SCHEMA {sql.Identifier(schema).as_string(conn)} TO "
        f"{sql.Identifier(role).as_string(conn)};")


def administrator_extensions(conn: psycopg.Connection, schema: str) -> str:
    """The statements that create the missing extensions the role `conn` connects as may not
    create itself, one per line, or "" when there are none.

    Read from the catalog and nothing is tried: an extension that is for superusers and not
    trusted (`vector` in the image pgvector publishes) takes one, and a trusted one CREATE on
    the database. A managed server may have a rule of its own that lets the role create it
    all the same."""
    installed = extension_schemas(conn)
    missing = [name for name in ENGINE_EXTENSIONS if name not in installed]
    with conn.cursor(row_factory=tuple_row) as cur:
        refused = {name for (name,) in cur.execute(
            "SELECT v.name FROM pg_catalog.pg_available_extension_versions v "
            "JOIN pg_catalog.pg_available_extensions a "
            "  ON a.name = v.name AND a.default_version = v.version "
            "WHERE v.name = ANY(%s) AND v.superuser "
            "  AND NOT (v.trusted AND has_database_privilege(current_database(), 'CREATE')) "
            "  AND NOT (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user)",
            (missing,))}
    target = extension_target(installed, schema)
    return "\n".join(_create_extension_statement(conn, name, schema, target)
                     for name in missing if name in refused)


def _create_extension_statement(conn: psycopg.Connection, name: str, schema: str,
                                target: str) -> str:
    """The statement that installs one of ENGINE_EXTENSIONS for an engine in `schema`.

    An engine in a schema of its own names the schema outright (`target`, from
    `extension_target`), so the extension can never land in the engine schema (the first
    on its path). An install in `public` gets the statement its migration files have
    always run, with no SCHEMA clause, so the extension lands exactly where it always did."""
    if schema == PUBLIC_SCHEMA:
        return f"CREATE EXTENSION IF NOT EXISTS {name};"
    # `public` is written bare, as an administrator would type it; any other name is quoted,
    # because it came out of the catalog and may need it.
    where = target if target == EXTENSION_SCHEMA else sql.Identifier(target).as_string(conn)
    return f"CREATE EXTENSION IF NOT EXISTS {name} SCHEMA {where};"


def _integrated_extension_refusal(conn: psycopg.Connection, schema: str,
                                  missing: Sequence[str], target: str) -> SchemaRefusal:
    """The `extension-missing` refusal of `integrated` mode, which never creates an
    extension: the problem, then the statements an administrator runs. One builder, because
    the open-time check (`check_schema`) and `ensure_extensions` must say the same thing."""
    plural = "s" if len(missing) > 1 else ""
    return SchemaRefusal(
        "extension-missing",
        f'The engine in schema "{schema}" needs the extension{plural} '
        f'{", ".join(missing)}, which this database does not have, and in integrated '
        f'mode the engine never creates one. Have an administrator run:',
        "\n".join(_create_extension_statement(conn, name, schema, target)
                  for name in missing))


def ensure_extensions(conn: psycopg.Connection, *, schema: str = PUBLIC_SCHEMA,
                      mode: str = "managed") -> list[str]:
    """Make sure the three extensions exist before any migration file runs. Returns the
    names this call created; `[]`, after one catalog read, when all were already there.

    `integrated` never executes anything, in any schema: a missing extension is refused
    (`SchemaRefusal("extension-missing")`) with the SQL an administrator runs. `managed`
    creates each missing one, and a failure (`vector` is not a trusted extension, so an
    ordinary role may not create it) becomes the same refusal, naming every extension
    still missing, instead of a raw driver error half-way through the migration files.

    For an engine in a schema of its own, a missing one goes where `extension_target` says:
    beside the installed ones when they share a schema, else `public`."""
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
    installed = extension_schemas(conn)
    missing = [name for name in ENGINE_EXTENSIONS if name not in installed]
    if not missing:
        return []
    target = extension_target(installed, schema)
    if mode == "integrated":
        raise _integrated_extension_refusal(conn, schema, missing, target)
    statements = [_create_extension_statement(conn, name, schema, target) for name in missing]
    created: list[str] = []
    for position, (name, statement) in enumerate(zip(missing, statements)):
        try:
            # Its own (sub)transaction: a refusal leaves the caller's transaction usable,
            # and with it the migration lock that transaction may hold.
            with conn.transaction():
                conn.execute(statement)
        except psycopg.Error as exc:
            reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
            raise SchemaRefusal(
                "extension-missing",
                f'The engine in schema "{schema}" needs the extension {name} and could '
                f'not create it ({reason}). Have an administrator run:',
                "\n".join(statements[position:])) from exc
        created.append(name)
    return created


def migrations_table(schema: str) -> sql.Composable:
    """The engine's version table as an SQL name: unqualified for an install in `public`
    (whatever its search path resolves, as ever), qualified by the schema otherwise, so
    that a host application's own `public.schema_migrations` is never the one read."""
    if schema == PUBLIC_SCHEMA:
        return sql.Identifier("schema_migrations")
    return sql.Identifier(schema, "schema_migrations")


def _applied_versions(conn: psycopg.Connection, schema: str = PUBLIC_SCHEMA) -> set[str]:
    # A catalog probe, not "SELECT and catch UndefinedTable": the rollback that catch
    # needed would also drop migrate()'s transaction-scoped lock (and is forbidden
    # inside a caller's conn.transaction() block).
    with conn.cursor(row_factory=tuple_row) as cur:
        if schema == PUBLIC_SCHEMA:
            if not cur.execute("SELECT to_regclass('schema_migrations') IS NOT NULL"
                               ).fetchone()[0]:
                return set()
            return {v for (v,) in cur.execute("SELECT version FROM schema_migrations")}
        # By schema and name in the catalog: an unqualified probe would find a host's
        # table of the same name further down the path while the engine's does not exist.
        if cur.execute(
                "SELECT 1 FROM pg_catalog.pg_class c "
                "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = %s AND c.relname = 'schema_migrations' "
                "  AND c.relkind IN ('r', 'p')", (schema,)).fetchone() is None:
            return set()
        return {v for (v,) in cur.execute(
            sql.SQL("SELECT version FROM {}").format(migrations_table(schema)))}


def applied_versions(conn: psycopg.Connection, schema: str = PUBLIC_SCHEMA) -> set[str]:
    """The migration versions the engine in `schema` has recorded, read as `migrate()`
    reads them (an empty set when it has no version table yet). For a one-shot command
    that applies no migration itself but must not run against a database that lacks a
    given one."""
    return _applied_versions(conn, schema)


def _refuse_install_elsewhere(conn: psycopg.Connection, schema: str) -> None:
    """Raise `SchemaRefusal("install-elsewhere")` when another schema of this database
    holds an engine install. For a database in which `schema` does not record the first
    migration: `migrate` looks before it builds anything, `pending_migrations` before it
    reports every migration as missing. The fix differs with how the process was started:
    a boot in `public` named no config, any other names a different schema."""
    if schema == PUBLIC_SCHEMA:
        elsewhere = _install_in_another_schema(conn)
        if elsewhere is not None:
            raise SchemaRefusal(
                "install-elsewhere",
                f'This database already holds an engine install in schema '
                f'"{elsewhere}" (its schema_migrations records {FIRST_MIGRATION}), '
                f'and this process was started as an install in "public": migrating '
                f'would build a second, empty engine beside it.',
                f'Start this process with KB_CONFIG naming the kb.toml whose '
                f'[database] schema is "{elsewhere}".')
    else:
        elsewhere = _install_in_another_schema(conn, exclude=schema)
        if elsewhere is not None:
            raise SchemaRefusal(
                "install-elsewhere",
                f'This database already holds an engine install in schema '
                f'"{elsewhere}" (its schema_migrations records {FIRST_MIGRATION}), '
                f'and this process was configured for schema "{schema}": migrating '
                f'would build a second, empty engine beside it.',
                f'Set schema = "{elsewhere}" under [database] in kb.toml; the engine '
                f'never moves or copies an install.')


def pending_migrations(conn: psycopg.Connection, *,
                       schema: str = PUBLIC_SCHEMA) -> list[str]:
    """The migrations the engine in `schema` has not recorded, in the order `migrate`
    would apply them; empty when it is current. Every `*.sql` file of `MIGRATIONS_DIR`
    whose stem is not an applied version.

    It reads the catalog and the engine's own version table and writes nothing: no lock,
    no schema, no extension. For a schema other than `public`, `conn` should be one the
    engine opened or checked; nothing here depends on its search path.

    A version the table records and no file carries (a newer engine applied it) is
    ignored, as `migrate` ignores it.

    When the schema does not record the first migration, the look `migrate` makes for an
    engine install in another schema is made first, and the same
    `SchemaRefusal("install-elsewhere")` is raised: a process that was started without
    the config naming that schema is told so, and is never told that the database lacks
    every migration."""
    applied = _applied_versions(conn, schema)
    if FIRST_MIGRATION not in applied:
        _refuse_install_elsewhere(conn, schema)
    return [path.stem for path in sorted(MIGRATIONS_DIR.glob("*.sql"))
            if path.stem not in applied]


_MIGRATE_LOCK = "kb_core_migrate"     # advisory-lock key (hashtext) for migrate()


def migrate(conn: psycopg.Connection, *, schema: str = PUBLIC_SCHEMA,
            mode: str = "managed") -> list[str]:
    """Apply any unapplied *.sql migrations in order. Returns versions applied.

    The version key is the file's full stem, not its numeric prefix, so two files
    may share a number: 0048_llm_jobs and 0048_mcp_trace_turns both exist because two
    branches each took 0048 before merging. That is intentional and harmless (both
    apply, in name order) -- and the files must never be renamed, since a rename
    changes a version key every existing database has already recorded. New
    migrations take a fresh number; test_migration_prefixes refuses a new duplicate.

    Serialised by an advisory lock: every daemon migrates at startup and kb-run starts
    them all at once, so on a fresh database they raced to create schema_migrations and
    crashed with UniqueViolation (pg_type_typname_nsp_index). Whoever gets the lock
    second sees the work already applied.

    On a normal (non-autocommit) connection the lock is TRANSACTION-scoped and the
    migrations run inside that one transaction, so the lock is released only when the
    caller commits — after the schema is durable, never before. Commit is the caller's,
    as it always was: `migrate_pool` and `with psycopg.connect(...)` commit on exit, and
    a caller inside its own conn.transaction() block keeps control of it. On an
    autocommit connection each migration commits on its own and a session lock is held
    for the duration instead.

    Before the first file, under the same lock (so two daemons starting together do not
    race to create the schema or an extension either):

    - For a `schema` other than `public`, the connection must already be on the engine's
      search path (`SchemaRefusal("path-not-set")` otherwise, before anything is created:
      on a plain connection the files would build a second engine in `public`). Being on
      it is not taken as proof of where it came from: the whole start-up check is run
      again on this connection (`require_engine_connection`), so one that was put on the
      path by hand is refused for an install already in `public`, or for a host table
      within reach, exactly as `connect` and `open_pool` would have refused it. For a
      connection they opened that is a few catalog reads which find nothing new.
    - The applied versions are read from the engine's own version table:
      `schema_migrations` by that bare name for `public`, exactly the statement it always
      ran, and by qualified name (a catalog probe first) for any other schema.
    - A first migrate (no version table of its own yet) looks once, in the catalog, for an
      engine install in another schema, and refuses (`SchemaRefusal("install-elsewhere")`)
      when there is one. In `public` this process was started without the config that
      names that schema; in any other schema its config names a different one. Either way
      migrating would build a second, empty engine beside the real one. A database that
      already has its install in the configured schema never gets this look, and a fresh
      database passes it with nothing found. The fix differs: a `public` boot is told to
      start with `KB_CONFIG`, any other to set the schema the install is in.
    - For a schema other than `public`, the schema is then created if it is missing
      (`ensure_schema`): only after that look, so a refusal leaves no empty schema behind.
    - The three extensions are ensured (`ensure_extensions`): outside the engine schema,
      and never created at all when `mode` is `integrated`. For an install in `public`
      with all three present, which is every working install, that is one catalog read.

    Each new version is then recorded in that same version table, by the same name.
    """
    if conn.autocommit:
        conn.execute("SELECT pg_advisory_lock(hashtext(%s))", (_MIGRATE_LOCK,))
    else:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (_MIGRATE_LOCK,))
    try:
        if schema != PUBLIC_SCHEMA:
            require_engine_connection(conn, schema, mode=mode)
        # Before `ensure_schema`: for a schema other than `public` this is a catalog probe
        # that finds nothing when the schema does not exist yet, so a refusal below leaves
        # no empty schema behind.
        applied = _applied_versions(conn, schema)
        if FIRST_MIGRATION not in applied:
            _refuse_install_elsewhere(conn, schema)
        if schema != PUBLIC_SCHEMA:
            ensure_schema(conn, schema)
        ensure_extensions(conn, schema=schema, mode=mode)
        if schema == PUBLIC_SCHEMA:
            record = "INSERT INTO schema_migrations (version) VALUES (%s)"
        else:
            record = sql.SQL("INSERT INTO {} (version) VALUES (%s)").format(
                migrations_table(schema))
        newly: list[str] = []
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            version = path.stem
            if version in applied:
                continue
            statements = path.read_text()
            with conn.transaction():
                conn.execute(statements)
                conn.execute(record, (version,))
            newly.append(version)
        return newly
    finally:
        if conn.autocommit:
            conn.execute("SELECT pg_advisory_unlock(hashtext(%s))", (_MIGRATE_LOCK,))


def migrate_pool(pool: ConnectionPool, *, schema: str = PUBLIC_SCHEMA,
                 mode: str = "managed") -> list[str]:
    """Run migrations on a fresh pooled connection. `schema` and `mode` are `migrate`'s."""
    with pool.connection() as conn:
        return migrate(conn, schema=schema, mode=mode)
