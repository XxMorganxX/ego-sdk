"""`Engine`: the one way a process gets a database pool and a `KnowledgeBase`.

This module is the single place a pool is opened and a `KnowledgeBase` constructed. Every
daemon, command and server goes through `Engine.open`, and a test enforces that no other
module constructs one, so there is exactly one answer to "which config, which database,
which policy is this process running with".

What `open` does is deliberately little:

- **It resolves the config, then opens the pool, and nothing else.** No migration runs
  (`migrate()` is a separate, explicit call: some commands must never migrate), no
  `KnowledgeBase` is built (that happens on first use of `engine.kb`, so a command can
  read from the pool and ask for confirmation first), and no routing, enrichment or policy
  file is read. The paths in `[files]` are only carried: a process that never runs a model
  starts with no routing file in reach.
- **A config that was named is read before anything connects.** A broken `kb.toml` stops
  the process with nothing opened.
- **An install that named no `kb.toml` reads nothing at all here.** Its database URL is
  `KB_DATABASE_URL`, and its config is resolved from the environment only when something
  asks for `engine.config`. A process that never looked at `sources.toml` still does not.
- **The pool is opened with exactly the sizing it was given**, the DSN positional and the
  sizes as keywords, so `open_pool`'s own defaults stay the defaults.
- **An engine in `public` gets the pool, the migration and the `KnowledgeBase` it always
  got.** `[database] schema = "public"`, and every install that named no `kb.toml`, adds
  no argument to any of the three. The one exception is `mode = "integrated"`, which
  reaches the migration alone: it must not create an extension in any schema.
- **An engine in a schema of its own is checked when it opens.** The schema and the mode
  go to `open_pool`, which refuses a database the engine must not start in
  (`kb_core.db.SchemaRefusal`) and puts every connection on the engine's search path. A
  pool the engine was handed is not reconfigured, but it is checked no less: the same
  refusals apply to its database, and one of its connections must already be on that
  path, search the schemas the extensions live in, and reach no host table through any
  further schema its owner left on it (`kb_core.db.require_engine_connection`). Both
  read the catalog and nothing else: `open` still writes nothing and
  creates nothing. `migrate()` gets the same schema and mode, and the `KnowledgeBase`
  gets the schema, so its table browser shows that schema only.
- **A pool the engine opened is the engine's to close; one it was handed is not.** That
  holds for `close()` and for a migration that fails.

`engine_env` is how a config reaches the code behind the engine. That code reads its
settings from an environment mapping, so a config that relocates a default file or turns
embedding off is expressed as a view of the environment with those few variables
replaced. The real environment is never written.

`embedder()` is the one way a process gets an embedder: the factory in
`kb_core.embedder`, called with this engine's view of the environment and its
`KnowledgeBase`, so every vector is checked against the database it is for. It is built on
first use, like the `KnowledgeBase`: opening an engine still reads no routing file.

`kb` is the one way a config's `[preferences]` reach a process. When the engine's own
config sets any, building the `KnowledgeBase` goes through
`kb_core.preferences.apply_preferences`: the install's categories are added to the policy,
every set preference is checked to have a place to render in the prompts this install
sends, and the `KnowledgeBase` is built with them, so the daemons' passes (built from
`kb.preferences`) and the prompts it reads by name agree. An engine with nothing set, which
includes every install without a `kb.toml` and every tenant engine, takes none of this
path: it reads no enrichment or prompt file to build its `KnowledgeBase` and passes the
keywords it always passed.

`migrate_at_start` is what an entry point calls in place of `engine.migrate()`, and it is
where `[database] migrate` is read. With `auto`, and for every engine that has no config
in hand (an install that named no `kb.toml`), it is `engine.migrate()` and nothing else:
no extra query, and the config is not resolved to find out. With `manual` it applies
nothing: `require_migrated` reads which migrations the schema lacks and, when there are
any, closes the engine and raises `kb_core.db.MigrationsPending`. `require_migrated` by
itself is for the commands that never migrate and must not run on a stale schema either;
`start_schema` is the daemons' wrapper, which prints the refusal as one line and exits 1.
`Engine.migrate` itself is unchanged and applies whatever the setting says: it is what
`kb migrate`, and a host that embeds the engine, call.

`open_pool`, `migrate_pool`, `pending_migrations`, `KnowledgeBase`, `default_registry`,
`build_sources`, `build_embedder` and `load_config` are imported here by name and looked
up through this module at call time: they are the points a test replaces.
`apply_preferences` is reached through its module, `kb_core.preferences`, for the same
reason.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from collections import ChainMap
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from psycopg_pool import ConnectionPool

from kb_core import preferences as engine_preferences
from kb_core import telemetry
from kb_core.config import (
    ConfigError,
    EngineConfig,
    LoadedConfig,
    config_path,
    load_config,
    require_supported,
    with_origin,
)
from kb_core.config.legacy import embedding_enabled
from kb_core.db import (
    PUBLIC_SCHEMA,
    MigrationsPending,
    migrate_pool,
    open_pool,
    pending_migrations,
    require_engine_connection,
)
from kb_core.embedder import Embedder, build_embedder
from kb_core.ingest.config import SourceConfig
from kb_core.ingest.inbox import Inbox
from kb_core.ingest.sources import build_sources
from kb_core.knowledge_base import KnowledgeBase
from kb_core.policy import Policy, PolicyError, load_policy
from kb_core.prompts import prompts_base_dir
from kb_core.registry import default_registry
from kb_core.sync import SyncResult, SyncService

_log = logging.getLogger(__name__)

# The variable an install with no `kb.toml` takes its database URL from.
_DSN_ENV = "KB_DATABASE_URL"
# The variables the existing loaders read, and which `[files]` key stands in for each.
_POLICY_ENV = "KB_POLICY_CONFIG"
_ENRICHMENT_ENV = "KB_ENRICHMENT_CONFIG"
_FILE_VARIABLES = ((_POLICY_ENV, "policy"), ("KB_INFERENCE_ROUTING", "inference"),
                   (_ENRICHMENT_ENV, "enrichment"))
_EMBED_ENV = "KB_EMBED_ENABLED"

# Config notices already logged by this process. Several engines are opened from one
# config in a shared process, and each restart of a job would otherwise repeat them.
_REPORTED: set[str] = set()
_REPORTED_LOCK = threading.Lock()


def _report(notices: tuple[str, ...]) -> None:
    """Log each notice, once per process per distinct text. A command writes the record
    to stderr, where the line was printed before it was logged."""
    for text in notices:
        with _REPORTED_LOCK:
            if text in _REPORTED:
                continue
            _REPORTED.add(text)
        _log.info(f"[kb] config: {text}")


def _differences(config: EngineConfig, env: Mapping[str, str]) -> dict[str, str]:
    """The variables whose value under `config` is not the one `env` already gives.

    A file path the config sets and the environment does not already name, and the embed
    switch when the two disagree. Empty when the config was itself translated from `env`,
    which is every install that has no `kb.toml`."""
    extra: dict[str, str] = {}
    for variable, key in _FILE_VARIABLES:
        value = getattr(config.files, key)
        if value is not None and value != env.get(variable):
            extra[variable] = value
    if embedding_enabled(env) != config.embedding.enabled:
        extra[_EMBED_ENV] = "1" if config.embedding.enabled else "0"
    return extra


def _view(extra: dict[str, str], env: Mapping[str, str]) -> Mapping[str, str]:
    return ChainMap(extra, env) if extra else env


def engine_env(config: EngineConfig, env: Mapping[str, str]) -> Mapping[str, str]:
    """The environment as `config` sees it.

    The loaders behind the engine (policy, inference routing, enrichment passes, the embed
    switch) read an environment mapping. This is `env` with `KB_POLICY_CONFIG`,
    `KB_INFERENCE_ROUTING` and `KB_ENRICHMENT_CONFIG` replaced by the config's `[files]`
    paths where it sets one, and `KB_EMBED_ENABLED` replaced where `[embedding] enabled`
    disagrees with it. The config wins in each case: a config built in Python is taken as
    fully resolved, and one read from a file already had its notice about a variable it
    overrides.

    When nothing differs the result is `env` itself, the same object. Otherwise it is a
    layered view over `env`; `env` is never written.

    A module-level function because the tenancy layer needs the same view to choose the
    owner's policy before any engine exists."""
    return _view(_differences(config, env), env)


def files_policy_error(exc: PolicyError, config_file: Path | None) -> PolicyError:
    """`exc`, raised loading a policy file that `[files] policy` named, saying so.

    The engine's view of the environment carries that path as `KB_POLICY_CONFIG`, so the
    policy loader blames the variable, which the operator never set. Only that wording is
    replaced; any other policy error is returned as it was raised.

    A module-level function because the tenancy layer loads the owner's policy from the
    same view before any engine exists."""
    named = f"(set by {_POLICY_ENV})"
    if named not in str(exc):
        # Returned as it is, so a subclass (a `PreferenceError`) and its cause survive.
        return exc
    where = "the engine config" if config_file is None else str(config_file)
    return PolicyError(str(exc).replace(named, f"(set by [files] policy in {where})"))


def policy_error_for(exc: PolicyError, config: EngineConfig, env: Mapping[str, str],
                     config_file: Path | None) -> PolicyError:
    """`exc`, raised loading a policy through `engine_env(config, env)`, worded for the
    operator of `config`.

    When `[files] policy` is what put the policy path into that view, the error names the
    setting and `config_file` instead of `KB_POLICY_CONFIG` (`files_policy_error`).
    Otherwise, which includes every install with no `kb.toml`, `exc` itself is returned:
    the variable it names is the one that was set.

    For the commands that load the policy from the engine's view before any engine
    exists (`kb serve`, `kb config`, the sync command, the tenancy layer), so that one
    fault reads the same wherever it is found."""
    if _POLICY_ENV not in _differences(config, env):
        return exc
    return files_policy_error(exc, config_file)


def open_or_exit(label: str, *args, **kwargs) -> Engine:
    """`Engine.open` for a daemon's `main`: a config no engine can be opened with (a
    reserved schema, telemetry switched on where the OpenTelemetry API cannot be imported)
    ends the process with status 1 and one line on stderr, `[label] config: ...`, as the
    daemons already end for a source they cannot build, and no traceback."""
    try:
        return Engine.open(*args, **kwargs)
    except ConfigError as exc:
        raise SystemExit(f"[{label}] config: {exc}") from None


def require_llm_passes(engine: Engine, label: str) -> None:
    """Stop a daemon that exists only to make model calls when its engine's config has
    `[enrichment] llm_passes = false`: close the engine, print one line on stderr under
    `label` naming the setting, and exit with status 1. Called right after `Engine.open`,
    so nothing has been migrated or written. Returns when the passes are on: an install
    whose `kb.toml` or in-code config says `llm_passes = true`, and every install with no
    `kb.toml`."""
    if engine.llm_passes:
        return
    where = engine.config_file or "the engine config"
    engine.close()
    print(f"[{label}] config: enrichment.llm_passes: is false in {where}, and this daemon "
          "only makes model calls, so it does not start", file=sys.stderr, flush=True)
    raise SystemExit(1)


def _migrates_by_hand(engine: Engine) -> bool:
    """Whether this engine's config says `[database] migrate = "manual"`. False for an
    engine with no config in hand, which is every install that named no `kb.toml`: no
    variable sets the key, so the answer is known without resolving a config (and so
    without reading a sources file this process may never look at)."""
    config = engine._config
    return config is not None and config.database.migrate == "manual"


def require_migrated(engine: Engine) -> None:
    """Refuse to go on when this install applies its migrations by hand and the schema
    lacks one: close the engine and raise `kb_core.db.MigrationsPending`, which names
    every missing version. Nothing is applied.

    Does nothing, and runs no query, unless the engine's config says `[database] migrate =
    "manual"`. So under `auto`, and for an install that named no `kb.toml`, a command that
    calls this runs exactly the statements it ran before the setting existed.

    Under `manual` it is one read of the catalog and the version table on a pooled
    connection. It creates nothing, which is why a missing extension is not found here:
    `kb migrate` finds it. A database that holds the engine in another schema is refused
    as `migrate` refuses it (`SchemaRefusal("install-elsewhere")`). When the read fails, a
    pool the engine opened is closed before the error is re-raised, as `Engine.migrate`
    does for a migration that fails."""
    if not _migrates_by_hand(engine):
        return
    try:
        with engine.pool.connection() as conn:
            pending = pending_migrations(conn, schema=engine.schema)
    except BaseException:
        with suppress(Exception):           # the error of the read stays the primary one
            engine.close()
        raise
    if pending:
        engine.close()
        raise MigrationsPending(pending, engine.schema)


def pending_migration_names(engine: Engine) -> list[str]:
    """The migrations this engine's schema lacks, in the order `migrate` would apply
    them; empty when the schema is current.

    One read of the catalog and the version table on a pooled connection
    (`kb_core.db.pending_migrations`). It writes nothing and creates nothing, reads no
    setting (the answer is the same whatever `[database] migrate` says) and leaves the
    engine open whatever it finds: the caller decides what a stale schema means. It is
    what the memory API asks before it serves, where `require_migrated` is the check of
    the shipped entry points under `migrate = "manual"`.

    Raises what the read raises: `SchemaRefusal("install-elsewhere")` for a database
    that holds the engine in another schema, and the driver's own error when the
    database cannot be reached."""
    with engine.pool.connection() as conn:
        return pending_migrations(conn, schema=engine.schema)


def migrate_at_start(engine: Engine) -> list[str]:
    """What an entry point does about migrations as it starts; returns the versions it
    applied.

    With `[database] migrate = "auto"`, the default, and for an engine with no config in
    hand: `engine.migrate()`, the call every entry point made before the setting existed.
    With `manual`: `require_migrated`, which applies nothing and raises
    `kb_core.db.MigrationsPending` when the schema lacks a migration; the result is then
    the empty list."""
    if not _migrates_by_hand(engine):
        return engine.migrate()
    require_migrated(engine)
    return []


def start_schema(engine: Engine, label: str, *, migrate: bool = True) -> None:
    """`migrate_at_start` for a daemon: a schema that lacks a migration under `[database]
    migrate = "manual"` is one line on stderr under `label`, naming the missing versions
    and `kb migrate`, and exit status 1. The engine is closed by then.

    `migrate=False` is for a process that never applies a migration: it only makes the
    check (`require_migrated`). Every other error is raised as it was."""
    try:
        if migrate:
            migrate_at_start(engine)
        else:
            require_migrated(engine)
    except MigrationsPending as exc:
        print(f"[{label}] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


class Engine:
    """One install's engine: its config, its pool and its `KnowledgeBase`.

    Build one with `Engine.open`. It is a context manager; leaving the block closes the
    pool if the engine opened it. Safe to share between threads."""

    def __init__(self, *, pool: ConnectionPool, owns_pool: bool, dsn: str | None,
                 config: EngineConfig | None, env: Mapping[str, str],
                 policy: Policy | None, schema: str, mode: str,
                 config_file: Path | None = None,
                 provenance: Mapping[str, str] | None = None) -> None:
        """Use `Engine.open`. This only records what `open` resolved."""
        self._pool = pool
        self._owns_pool = owns_pool
        self._dsn = dsn
        # Where the tables live and who manages the database. Kept apart from the config
        # because an install that named no kb.toml has none in hand, and is `public`.
        self._schema = schema
        self._mode = mode
        # None for an install that named no kb.toml, until something asks for the config.
        self._config = config
        # The kb.toml `config` was read from; None for a config built in code.
        self._config_file = config_file
        # Where each of the config's values came from (`LoadedConfig.provenance`), so that
        # a refusal found after loading can name the input that holds the value. Empty for
        # a config built in code; filled in when an install with no kb.toml resolves one.
        self._provenance: Mapping[str, str] = {} if provenance is None else provenance
        self._policy = policy
        # What the config changes about the environment. An engine with no config in hand
        # changes nothing: whatever it later resolves is a translation of this same `env`.
        self._extra = {} if config is None else _differences(config, env)
        self._env = _view(self._extra, env)
        self._kb: KnowledgeBase | None = None
        self._sources: list[SourceConfig] | None = None
        # One embedder per request timeout a caller asked for (None: the client's own)
        # and per kind of path: a writer and a reader are never the same object.
        self._embedders: dict[tuple[float | None, bool], Embedder] = {}
        self._closed = False
        # Reentrant: building the sources reads the config, which may itself be resolved
        # under this lock.
        self._lock = threading.RLock()
        self._sync_locks: dict[str, threading.Lock] = {}

    @classmethod
    def open(cls, config: EngineConfig | LoadedConfig | None = None, *,
             dsn: str | None = None, pool: ConnectionPool | None = None,
             max_size: int | None = None, min_size: int | None = None,
             policy: Policy | None = None,
             env: Mapping[str, str] | None = None) -> Engine:
        """Resolve the config and open the pool.

        `config` is an `EngineConfig`, the result of `load_config`, or None. With None the
        `kb.toml` named by `KB_CONFIG` is loaded when there is one; otherwise nothing is
        read and the install's existing inputs apply (see the module docstring).

        `dsn` beats the config's `[database] url`: a caller that got its DSN from the
        tenant registry keeps it. `pool` adopts a pool somebody else opened, which the
        engine will never close; it cannot be combined with `max_size` or `min_size`,
        which describe a pool the engine opens. `policy` is passed to the `KnowledgeBase`
        as it is. `env` is the environment to read instead of the process's own.

        A config that says `[telemetry] enabled = true` switches telemetry on for the
        whole process (`kb_core.telemetry.enable`), reporting to the providers the
        process set up. An engine opened with no config never resolves one to find out.

        Raises `ConfigError` for a config that is invalid or that no engine can be
        opened with, before anything connects, and `KeyError` naming the variable when no
        database URL is to be had. Raises `SchemaRefusal` (from `kb_core.db`) when the
        config names a schema other than `public` and the database fails the start-up
        check. An adopted pool gets that check too, on one of its connections, and is
        also refused when that connection is not on the schema's search path, does not
        search the schema the extensions live in, or searches a further schema in which
        the role reaches a host's tables. The engine leaves nothing open that it opened."""
        env = os.environ if env is None else env

        notices: tuple[str, ...] = ()
        config_file: Path | None = None
        provenance: Mapping[str, str] | None = None
        if config is None and config_path(env) is not None:
            config = load_config(env=env)
        if isinstance(config, LoadedConfig):
            notices = config.notices
            config_file = config.path
            provenance = config.provenance
            config = config.config
        if config is not None:
            require_supported(config)
            if config.telemetry.enabled:
                # Process-wide, and only for a config in hand that asks: an engine with no
                # config resolves none to find out.
                telemetry.enable()

        sizing = {name: size for name, size in (("max_size", max_size), ("min_size", min_size))
                  if size is not None}
        if pool is not None and sizing:
            raise ValueError("max_size and min_size size a pool the engine opens; "
                             "they cannot be given together with pool")

        if dsn is None and pool is None:
            # Both raise KeyError naming the variable when it is unset.
            dsn = config.database.url.require(env) if config is not None else env[_DSN_ENV]

        # An install that named no kb.toml is in `public`, and is not asked: resolving its
        # config here would read files this process may never look at.
        schema, mode = ((config.database.schema_name, config.database.mode)
                        if config is not None else (PUBLIC_SCHEMA, "managed"))
        # Empty for `public`, so such an engine opens its pool with exactly the arguments
        # it always did.
        target = {} if schema == PUBLIC_SCHEMA else {"schema": schema, "mode": mode}

        owns_pool = pool is None
        if pool is None:
            pool = open_pool(dsn, **sizing, **target)
        elif target:
            # Somebody else configured this pool. It is not put on the path here (that
            # would change connections its owner is using); it is refused unless it is
            # on it already, because every statement the engine runs names its tables
            # bare. And it is not believed for being on it: the same start-up check a
            # pool opened above went through is run on one of its connections, whose
            # own path must reach nothing of a host's either. All of it only reads.
            with pool.connection() as conn:
                require_engine_connection(conn, schema, mode=mode)
        _report(notices)
        return cls(pool=pool, owns_pool=owns_pool, dsn=dsn, config=config, env=env,
                   policy=policy, schema=schema, mode=mode, config_file=config_file,
                   provenance=provenance)

    def migrate(self) -> list[str]:
        """Apply the pending migrations and return their names.

        Never implied by `open`: the caller decides whether this process migrates. When it
        fails, a pool the engine opened is closed before the error is re-raised, so a
        failed start does not leak connections; an adopted pool is left to its owner.

        It applies them whatever `[database] migrate` says. The setting is honoured by
        `migrate_at_start`, which the shipped entry points call instead; this method is
        the operator's own step (`kb migrate`) and an embedding host's.

        The migration is told the schema and the mode only where they differ from an
        install in `public` that manages its own database, which is called with the pool
        alone, as ever. A schema of its own passes both. `public` with
        `mode = "integrated"` passes the mode, so that a missing extension is refused with
        the SQL to run instead of being created.

        Raises `SchemaRefusal` (from `kb_core.db`) for a database the migration must not
        run in. For an engine in `public` that is one case, and only on a first migrate:
        the database already holds an engine in another schema, so this process was
        started without the config that names it."""
        if self._schema != PUBLIC_SCHEMA:
            target = {"schema": self._schema, "mode": self._mode}
        elif self._mode != "managed":
            target = {"mode": self._mode}
        else:
            target = {}
        try:
            return migrate_pool(self._pool, **target)
        except BaseException:
            with suppress(Exception):       # the migration error stays the primary one
                self.close()
            raise

    @property
    def kb(self) -> KnowledgeBase:
        """The `KnowledgeBase`, built on first use and then kept.

        Built late so that opening an engine loads no policy and no prompt. The policy is
        the one passed to `open`. When none was passed and the config relocates the policy
        file, it is loaded from there, and a file that is not there is reported as named by
        `[files] policy`. When none was passed and the engine's environment disagrees with
        the process's on what the policy loader reads (`KB_POLICY_CONFIG`, `KB_TENANT`),
        it is loaded from the engine's environment. Otherwise `KnowledgeBase` loads it as it
        always has, from the process environment, which then gives the same answer. The
        prompt directory, which sits beside the enrichment file, is passed by the same rule:
        when the config relocates that file or the engine's `KB_ENRICHMENT_CONFIG` is not
        the process's. So an engine opened with an `env` of its own reads its policy and
        prompts from it, and every caller that passes the process environment, or a view
        that only adds to it, builds the `KnowledgeBase` with the keywords it always did.
        The schema is passed only when it is not `public`.

        When the engine's own config sets preferences, the policy (the one passed, else
        the one the engine's view of the environment names) goes through
        `apply_preferences`, which adds the categories and refuses a preference with
        nowhere to render; the prompt directory is the one beside the enrichment file of
        that same view, so the check and the `KnowledgeBase` read the same files; and the
        `KnowledgeBase` gets the preferences. The line saying what is set is logged once
        per process. A refusal raises `PreferenceError` (a `PolicyError`) and caches
        nothing, so asking again raises again.

        An engine with nothing set, or with no config in hand, never resolves a config to
        find out: it builds the `KnowledgeBase` exactly as before, with no preferences
        keyword and no extra file read."""
        if self._kb is None:
            with self._lock:
                if self._kb is None:
                    keywords: dict = {"policy": self._policy}
                    if self._policy is None and _POLICY_ENV in self._extra:
                        try:
                            keywords["policy"] = load_policy(self._env)
                        except PolicyError as exc:
                            raise files_policy_error(exc, self._config_file) from None
                    elif self._policy is None and self._disagrees(_POLICY_ENV, "KB_TENANT"):
                        keywords["policy"] = load_policy(self._env)
                    if _ENRICHMENT_ENV in self._extra or self._disagrees(_ENRICHMENT_ENV):
                        keywords["prompts_dir"] = prompts_base_dir(self._env)
                    if self._schema != PUBLIC_SCHEMA:
                        keywords["schema"] = self._schema
                    preferences = None if self._config is None else self._config.preferences
                    if not engine_preferences.is_default(preferences):
                        source = None if self._config_file is None else str(self._config_file)
                        prompts_dir = prompts_base_dir(self._env)
                        # Named only when off, so the call is the one it always was.
                        switch = {} if self.llm_passes else {"llm_passes": False}
                        keywords["policy"] = engine_preferences.apply_preferences(
                            self._env, preferences, policy=keywords["policy"], source=source,
                            prompts_dir=prompts_dir, **switch)
                        keywords["prompts_dir"] = prompts_dir
                        keywords["preferences"] = preferences
                    self._kb = KnowledgeBase(self._pool, default_registry(), **keywords)
                    if "preferences" in keywords:
                        _report((engine_preferences.start_up_line(preferences, source),))
        return self._kb

    def _disagrees(self, *names: str) -> bool:
        """Whether this engine's view of the environment gives any of `names` a value the
        process environment does not. `KnowledgeBase` reads the process environment when it
        is handed no policy or prompt directory, so only then must the engine hand them."""
        return any(self._env.get(name) != os.environ.get(name) for name in names)

    @property
    def llm_passes(self) -> bool:
        """`[enrichment] llm_passes`: whether this install runs LLM passes, and so makes
        completion calls at all. For an engine opened with a config it is what the config
        says, which is off unless the config turns it on. True for an install that named
        no `kb.toml`, whose passes were on before the switch existed; that is known
        without resolving its config, because no variable sets the switch."""
        return True if self._config is None else self._config.enrichment.llm_passes

    @property
    def config_file(self) -> Path | None:
        """The `kb.toml` this engine's config was read from, resolved; None for a config
        built in code and for an install that named no `kb.toml`."""
        return self._config_file

    @property
    def pool(self) -> ConnectionPool:
        return self._pool

    @property
    def dsn(self) -> str:
        """The database URL this engine connects with. For an adopted pool opened without
        one, the pool's own, read only when asked for."""
        return self._pool.conninfo if self._dsn is None else self._dsn

    @property
    def schema(self) -> str:
        """The schema the engine keeps its tables in: `[database] schema`, and `public`
        for an install that named no `kb.toml` (known without resolving its config)."""
        return self._schema

    @property
    def database_mode(self) -> str:
        """`managed` (the engine may create its schema and the extensions) or
        `integrated` (it never creates an extension): `[database] mode`, and `managed`
        for an install that named no `kb.toml`."""
        return self._mode

    @property
    def policy(self) -> Policy:
        """The policy the `KnowledgeBase` runs with (which builds it)."""
        return self.kb.policy

    @property
    def config(self) -> EngineConfig:
        """The resolved config. For an install that named no `kb.toml` it is translated
        from the environment on first access, and any notice is logged then."""
        if self._config is None:
            with self._lock:
                if self._config is None:
                    loaded = load_config(env=self._env)
                    _report(loaded.notices)
                    self._provenance = loaded.provenance
                    self._config = loaded.config
        return self._config

    @property
    def env(self) -> Mapping[str, str]:
        """The environment as this engine's config sees it (`engine_env`); pass it to
        anything that reads its settings from an environment mapping. For an install that
        named no `kb.toml`, the very mapping `open` was given."""
        return self._env

    def sources(self) -> list[SourceConfig]:
        """The enabled sources, each with its connector constructed. Built once: a
        connector instance keeps state between runs.

        A source that cannot be built raises `ConfigError` naming its setting and, when
        the value was not written in the `kb.toml` itself, where it was set: the variable
        (`(set by KB_VAULT_LAYER)`) or the legacy sources file (`(set in sources.toml)`).
        Nothing is cached, so asking again raises again."""
        if self._sources is None:
            with self._lock:
                if self._sources is None:
                    specs = self.config.sources
                    try:
                        self._sources = build_sources(specs)
                    except ConfigError as exc:
                        # The cause, not the ConfigError: a refusal raised `from None` (so as
                        # not to carry the rejected value) stays without one.
                        raise with_origin(exc, self._provenance,
                                          self._config_file) from exc.__cause__
        return self._sources

    def embedder(self, *, timeout: float | None = None, writes: bool = True) -> Embedder:
        """The embedder this install's routing names, bound to this engine's database.

        Built by the one factory, `kb_core.embedder.build_embedder`, from the engine's own
        view of the environment (so a routing file relocated by `[files] inference` is the
        one read) and its `KnowledgeBase` (so every vector is checked against the embedder
        this database records).

        `writes` says what the vectors are for. The default is a write-path embedder, for
        vectors that are stored: its first successful embed may record it as the
        database's own, or adopt the vectors a database held before embedders were
        recorded. Pass `writes=False` for anything that only compares a vector with stored
        ones and stores nothing, which is every search query and every preview: that
        embedder is still checked against the database's record and never writes it, so a
        search cannot decide what a database's vectors are.

        `timeout` is the limit for one request, for a caller that must not wait as long as
        a daemon may; without one the client keeps its own. Built once per `timeout` and
        `writes` and then kept, so the callers of one engine share one client and one
        width refusal.

        The first call reads the routing file and raises `RoutingError` when it is one no
        process would start with. Nothing is contacted until something is embedded.

        The embed switch is not read here. With `[embedding] enabled = false` (or
        `KB_EMBED_ENABLED=0` in an install with no `kb.toml`) the install has no embedder
        at all, and the caller is the one that checks: it reads
        `kb_core.config.legacy.embedding_enabled(engine.env)` and does not call this when
        the answer is no, as the daemons do. Called anyway, this builds the routed
        embedder, which is what the operator's own `kb-embed-backfill` wants."""
        key = (timeout, writes)
        with self._lock:
            if key not in self._embedders:
                # A writer is what the factory builds unasked, so it is asked for exactly
                # as before; only a reader names the flag.
                extra = {} if writes else {"writes": False}
                self._embedders[key] = build_embedder(self.env, self.kb, timeout=timeout,
                                                      **extra)
            return self._embedders[key]

    def sync(self, name: str, *, prune: bool | None = None, dry_run: bool = False) -> SyncResult:
        """Run one pull of the source `name` and return what it did.

        `prune` left as None is the source's configured setting. Two calls for the same
        source run one after the other: they share one connector instance, and a
        connector reports its read errors on itself."""
        cfg = self._source(name)
        if cfg is None:
            raise ValueError(f"source not configured: {name!r}")
        if cfg.mode != "pull":
            raise ValueError(f"source {name!r} is a push source; it has nothing to pull")
        with self._lock:
            lock = self._sync_locks.setdefault(name, threading.Lock())
        with lock:
            return SyncService(self.kb, self._pool).sync(
                cfg.adapter, prune=cfg.prune if prune is None else prune, dry_run=dry_run,
                pipeline=cfg.pipeline)

    def push(self, source: str, *, external_id: str | None, payload: dict,
             event_type: str = "upsert") -> int:
        """Stage one pushed event for the source `source` and return its inbox id. The
        event is decoded and stored when the source's inbox is next drained.

        Only the source name is checked. `event_type` goes to the inbox as given, as it
        does from every other writer; the decoder decides what it means."""
        cfg = self._source(source)
        if cfg is None or cfg.mode != "push":
            raise ValueError(f"source not configured: {source!r}")
        return Inbox(self._pool).append(source, external_id=external_id,
                                        event_type=event_type, payload=payload)

    def _source(self, name: str) -> SourceConfig | None:
        return next((cfg for cfg in self.sources() if cfg.source == name), None)

    def close(self) -> None:
        """Close the pool if the engine opened it. Calling it again does nothing."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if self._owns_pool:
            self._pool.close()

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
