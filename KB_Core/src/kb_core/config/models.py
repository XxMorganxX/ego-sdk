"""The typed engine config: what a `kb.toml` may say, as frozen Pydantic models.

`EngineConfig` is the one description of an install: where its database is, which sources
it pulls or receives, how its ingest daemon and local MCP listener are set up, and which
default files it replaces. The same object is built from a file or directly in Python, and
this module is only the shape and the rules: it reads no file, no environment variable and
no database, so it can be imported and validated anywhere.

Rules that hold for every model here:

- **Frozen.** A config is decided once, at startup; nothing reassigns a field afterwards.
  The freeze is attribute-level: no field can be reassigned, but `Source.options` is a
  plain dict, and a caller holding the config can still change what is in it. Build a new
  config to change one.
- **Unknown keys are errors**, at every level. A misspelt key that is silently ignored is a
  setting the operator believes is on.
- **Scalars are strict.** `enabled = "false"` and `port = "8030"` are errors, not a guess
  at what was meant: `bool("false")` is true.
- **Nothing here looks outside the value.** No host is resolved and no path is checked for
  existence. An install with no `kb.toml` has its current settings passed through these
  same models, so a constraint added here would change what that install does.
- **A rejected value is never repeated.** See `config_error` and `Secret`.
"""
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from datetime import timedelta
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    PlainValidator,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
)
from pydantic_core import PydanticCustomError, core_schema

from kb_core.config.durations import format_duration, parse_duration
from kb_core.config.preferences import Preferences


class ConfigError(ValueError):
    """One thing wrong with the config, named by the setting it belongs to.

    `field` is the dotted key as the operator wrote it (`database.schema`,
    `source.0.every`), `message` says what is wrong with it, and `str()` joins the two. A
    `ValueError`, so a caller that already catches the engine's configuration mistakes as
    `ValueError` keeps catching these."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field
        self.message = message


# How the models name two settings internally versus how a config file spells them. Pydantic
# reports the file's spelling already; this covers an error raised against the Python name.
_FILE_SPELLING = {"sources": "source", "schema_name": "schema"}

# Pydantic prefixes the text of a ValueError raised inside a validator with this.
_VALUE_ERROR_PREFIX = "Value error, "


def config_error(exc: ValidationError) -> ConfigError:
    """The first problem in a Pydantic `ValidationError`, as a `ConfigError`.

    Only the first: fixing one mistake often dissolves the ones reported after it, and a
    single line is what a daemon can usefully print before it exits.

    The message is built from the error's type and its text, never from its input. The
    rejected value may be a database URL with a password in it, written straight into the
    file where a reference belonged, and the place this message goes is a log. For the same
    reason a caller raises the result `from None`: the original error carries the input and
    would otherwise print in the traceback."""
    errors = exc.errors(include_url=False, include_context=False, include_input=False)
    if not errors:
        return ConfigError("config", "is not valid")
    first = errors[0]
    loc = [str(part) for part in first["loc"]]
    # Only this module's own models are respelt. An options model from a connector may well
    # have a field called `sources`, and it must be reported under its own name.
    if exc.title == "EngineConfig":
        if loc[:1] == ["sources"]:
            loc[0] = _FILE_SPELLING["sources"]
        if loc[:2] == ["database", "schema_name"]:
            loc[1] = _FILE_SPELLING["schema_name"]
    elif exc.title == "Database" and loc[:1] == ["schema_name"]:
        loc[0] = _FILE_SPELLING["schema_name"]
    if first["type"] == "extra_forbidden":
        message = "unknown key"
    else:
        message = first["msg"].removeprefix(_VALUE_ERROR_PREFIX)
    # An error against the document as a whole (not a table at all) has no key to name.
    return ConfigError(".".join(loc) or "config", message)


class Secret:
    """A reference to a secret, or (from Python only) the secret itself. Never prints.

    `Secret.env("KB_DATABASE_URL")` names an environment variable and is read only when
    something asks for the value; `Secret.value("...")` holds a literal for a program that
    got it from its own secret store. A config file can only write the first form, as
    `{ env = "NAME" }`: a secret typed into a file is one commit away from being published.

    `repr`, `str`, `format` and every serialisation give `<secret:env NAME>` or `<secret>`,
    so the object can sit in a config that is logged, printed or shown in a browser. The
    literal lives in a name-mangled slot and there is no instance `__dict__`, so a stray
    `vars()` or attribute dump has nothing to show either.

    Immutable, and equal to another `Secret` of the same kind and content."""

    __slots__ = ("_env_name", "__literal")

    def __init__(self, *, env_name: str | None = None, literal: str | None = None) -> None:
        """Use `Secret.env` or `Secret.value`; this takes exactly one of the two."""
        if (env_name is None) == (literal is None):
            raise TypeError("build a Secret with Secret.env(name) or Secret.value(value)")
        object.__setattr__(self, "_env_name", env_name)
        object.__setattr__(self, "_Secret__literal", literal)

    @classmethod
    def env(cls, name: str) -> Secret:
        """A reference to the environment variable `name`. Nothing is read here."""
        if not isinstance(name, str) or not name:
            raise ValueError("Secret.env takes the name of an environment variable")
        return cls(env_name=name)

    @classmethod
    def value(cls, value: str) -> Secret:
        """A secret the caller already holds. Not available from a config file."""
        if not isinstance(value, str):
            raise TypeError("Secret.value takes a string")
        return cls(literal=value)

    @property
    def env_name(self) -> str | None:
        """The variable this secret is read from, or `None` for a literal."""
        return self._env_name

    def resolve(self, env: Mapping[str, str] | None = None) -> str | None:
        """The secret's value, or `None` when its variable is not set. `env` is the mapping
        to read (the process environment when omitted), so a caller that was handed its own
        environment never has the real one consulted behind its back."""
        if self._env_name is None:
            return self.__literal
        return (os.environ if env is None else env).get(self._env_name)

    def require(self, env: Mapping[str, str] | None = None) -> str:
        """The secret's value; a `KeyError` naming the variable when it is not set, which is
        what reading `env[name]` directly raises."""
        if self._env_name is None:
            return self.__literal
        return (os.environ if env is None else env)[self._env_name]

    def __repr__(self) -> str:
        return "<secret>" if self._env_name is None else f"<secret:env {self._env_name}>"

    __str__ = __repr__

    def __format__(self, spec: str) -> str:
        return format(repr(self), spec)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Secret):
            return NotImplemented
        return (self._env_name, self.__literal) == (other._env_name, other.__literal)

    def __hash__(self) -> int:
        return hash((self._env_name, self.__literal))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("a Secret is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("a Secret is immutable")

    # Immutable, so a copy is the object itself. Stated explicitly because the default copy
    # restores slots with setattr, which the line above refuses.
    def __copy__(self) -> Secret:
        return self

    def __deepcopy__(self, memo: dict) -> Secret:
        return self

    def __getstate__(self) -> object:
        """Refuses. A pickle is one more rendering, and the default one would write a
        literal out in the clear; the object could not be restored from it anyway."""
        raise TypeError("a Secret does not pickle: that would write its value out")

    @classmethod
    def _validate(cls, value: object) -> Secret:
        """As a model field: a `Secret`, or a mapping whose only key is `env`.

        The error is a fixed sentence. A bare string here is almost always the secret
        itself, pasted where the reference belonged, so nothing about it is repeated."""
        if isinstance(value, Secret):
            return value
        if isinstance(value, Mapping) and set(value) == {"env"}:
            name = value["env"]
            if isinstance(name, str) and name:
                return cls(env_name=name)
        raise PydanticCustomError(
            "secret_reference",
            'a secret is written as { env = "NAME" }, the name of the environment variable '
            'that holds it; the value itself never goes in the config')

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: Any) -> core_schema.CoreSchema:
        return core_schema.no_info_plain_validator_function(
            cls._validate,
            # What a file holds, for the JSON Schema a settings panel renders from: the
            # reference, never the value (the validator does the checking itself).
            json_schema_input_schema=core_schema.typed_dict_schema(
                {"env": core_schema.typed_dict_field(core_schema.str_schema(min_length=1))}),
            # Always, not only for JSON: a `model_dump()` is what gets printed and logged.
            serialization=core_schema.plain_serializer_function_ser_schema(
                repr, return_schema=core_schema.str_schema(), when_used="always"),
        )


# Names a configured source may not take. `enrichment` and `promotion` are the scheduler's
# own job names. `agent`, `tree` and `entity` are sources the engine writes under itself
# (memories an agent wrote, folder nodes, entity nodes): a pull connector registered under
# one of them would see none of those nodes in its fetch and prune every one.
RESERVED_SOURCE_NAMES: frozenset[str] = frozenset(
    {"enrichment", "promotion", "agent", "tree", "entity"})

# The name is stored on every node (`nodes.source`) and used in job names and URLs.
_SOURCE_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,62}$"
# A Postgres identifier that needs no quoting, within its 63-character limit.
_SCHEMA_NAME_PATTERN = r"^[a-z_][a-z0-9_]{0,62}$"
# `package.module:Class`.
_CONNECTOR_PATH = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*")


def _not_reserved(name: str) -> str:
    if name in RESERVED_SOURCE_NAMES:
        raise ValueError(
            f"{name!r} is a name the engine uses itself "
            f"({', '.join(sorted(RESERVED_SOURCE_NAMES))}); choose another")
    return name


def _validate_connector(value: object) -> str | type:
    """An import path or a class, checked for shape only. Importing the module and checking
    what the class can do belongs to the code that builds the source, so that validating a
    config never runs a connector's module."""
    if isinstance(value, type):
        return value
    if isinstance(value, str) and _CONNECTOR_PATH.fullmatch(value):
        return value
    raise ValueError('expected an import path "package.module:Class" or the class itself')


def _connector_path(value: str | type) -> str:
    """How a connector is written down: the path as given, or a class as
    `module:qualname`."""
    if isinstance(value, type):
        return f"{value.__module__}:{value.__qualname__}"
    return value


def _validate_every(value: object) -> timedelta:
    """`"tick"` (once per scheduler heartbeat, stored as zero), a duration, or a
    `timedelta`. Replaces Pydantic's own reading of a `timedelta`, which accepts far more
    spellings than a config should."""
    if isinstance(value, timedelta):
        if value < timedelta(0):
            raise ValueError("a duration is zero or longer")
        return value
    if isinstance(value, str) and value == "tick":
        return timedelta(0)
    return parse_duration(value)


def _format_every(value: timedelta) -> str:
    return "tick" if not value else format_duration(value)


# How often a source runs when its `every` is not written.
_EVERY = timedelta(minutes=5)


def _validate_tick(value: object) -> float:
    """Seconds between scheduler heartbeats: a number, or a duration string.

    A number is kept as the float it is rather than passed through `timedelta`, which
    rounds to microseconds and has a maximum: an install with no `kb.toml` has its current
    value passed through here and must get the same number back."""
    if isinstance(value, str):
        return parse_duration(value).total_seconds()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('expected a number of seconds or a duration such as "20s"')
    seconds = float(value)
    # NaN fails both comparisons, so it is refused here along with the infinities.
    if not 0 <= seconds < float("inf"):
        raise ValueError("expected a finite number of seconds, zero or more")
    return seconds


_Port = Annotated[StrictInt, Field(ge=0, le=65535)]


class _Section(BaseModel):
    """What every config model shares; see the module docstring for why."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        populate_by_name=True,
        # Pydantic's own rendering of a validation error quotes the rejected input. Off, so
        # even an error nobody converted with `config_error` cannot print a pasted secret.
        hide_input_in_errors=True,
    )


class Database(_Section):
    """Where the engine's tables live."""

    url: Secret = Secret.env("KB_DATABASE_URL")
    # `schema` in a file and as a keyword; the attribute has another name because a field
    # called `schema` would shadow a method every Pydantic model has.
    schema_name: Annotated[StrictStr, Field(pattern=_SCHEMA_NAME_PATTERN)] = Field(
        default="kb", alias="schema")
    # managed: the engine may create extensions and its schema. integrated: it lives in a
    # database someone else owns and creates only its own schema.
    mode: Literal["managed", "integrated"] = "managed"
    # auto: every entry point that migrates applies the pending migrations as it starts.
    # manual: each of them refuses to start on a schema that lacks one, naming what is
    # missing, and `kb migrate` is what applies them.
    migrate: Literal["auto", "manual"] = "auto"


class Source(_Section):
    """One configured source: a connector, the name its nodes are stored under, and how
    often it runs.

    Whether it is pulled or pushed is not written here; it follows from the connector.
    `prune` left as `None` means the default for that kind, decided when the source is
    built."""

    name: Annotated[StrictStr, Field(pattern=_SOURCE_NAME_PATTERN), AfterValidator(_not_reserved)]
    connector: Annotated[
        str | type,
        PlainValidator(_validate_connector, json_schema_input_type=str),
        PlainSerializer(_connector_path, return_type=str),
    ]
    # A number of seconds or a duration string, as `_validate_every` reads it. The schema's
    # default is given as the text the field serialises to: left to Pydantic, the
    # validation-mode schema writes the `timedelta` as ISO 8601 ("PT5M"), which the config's
    # own duration parser refuses.
    every: Annotated[
        timedelta,
        PlainValidator(_validate_every, json_schema_input_type=float | str),
        PlainSerializer(_format_every, return_type=str),
    ] = Field(default=_EVERY, json_schema_extra={"default": _format_every(_EVERY)})
    enrich: StrictBool = True
    enabled: StrictBool = True
    prune: StrictBool | None = None
    # Checked against the connector's own options model when the source is built.
    options: dict[StrictStr, Any] = Field(default_factory=dict)


class Receiver(_Section):
    """The ingest daemon's HTTP receiver for pushed events."""

    enabled: StrictBool = False
    host: StrictStr = "127.0.0.1"
    port: _Port = 8030
    secret: Secret = Secret.env("KB_INGEST_SECRET")


class Ingest(_Section):
    """The ingest daemon: its scheduler heartbeat and its receiver."""

    tick: Annotated[float, PlainValidator(_validate_tick, json_schema_input_type=float | str)] = 20.0
    receiver: Receiver = Field(default_factory=Receiver)


class Mcp(_Section):
    """The local MCP listener. The authenticated public listener is a separate process
    with its own settings and is not described here."""

    # `http` and `streamable-http` are two spellings of one transport; both work today.
    transport: Literal["stdio", "http", "streamable-http", "sse"] = "stdio"
    host: StrictStr = "127.0.0.1"
    port: _Port = 3000


class Embedding(_Section):
    """Whether the install has an embedder, and so search by meaning.

    Off is the default, for a `kb.toml` that leaves the key out and for a config built in
    code: nothing is embedded until an embedder is configured. Off, the install has no
    embedder at all: no vector is made for a note, an entity, a concept or a search query,
    no embedding provider is asked anything (a key included), and search is by words. The
    LLM passes are decided by `[enrichment]` alone, and run without an embedder.

    On, everything above is embedded by whatever the inference routing names for `embed`.
    `enabled = true` goes with a routing whose embedder the install can reach: the routing
    shipped with the engine sends `embed` to a local inference server, a separate program
    this package does not install, and an OpenAI-compatible endpoint is the other choice.

    An install with no `kb.toml` is not read through this default: there `KB_EMBED_ENABLED`
    decides, and embedding is on unless it says otherwise, as it was before the default
    changed (`kb_core.config.legacy.embedding_enabled`)."""

    enabled: StrictBool = False


class Enrichment(_Section):
    """Whether the engine runs LLM passes over what it stores.

    Off is the default, for a `kb.toml` that leaves the key out and for a config built in
    code: an install makes no completion call until it says what answers one. Off, no
    enrichment file and no prompt is read, the daemons that exist only to call a model do
    not start, no completion provider is asked for anything (a key included), and a
    `[files] enrichment` path is carried without being opened. Embedding is decided by
    `[embedding]` alone.

    On, the passes are served by whatever the inference routing names for each task, and
    a note an agent writes is analysed like any other note, with every pass but the triage
    gate. `llm_passes = true` goes with a routing the install can reach: the routing
    shipped with the engine sends every pass to the `claude` command-line tool.

    No variable sets the key. An install with no `kb.toml` is not read through this
    default: its passes stay on, as they were before the key existed
    (`kb_core.config.legacy.legacy_values`)."""

    llm_passes: StrictBool = False


class Telemetry(_Section):
    """Whether the engine reports OpenTelemetry spans and metrics (`kb_core.telemetry`).

    Off is the default, and no variable sets the key, so an install with no `kb.toml` is
    always off. Off, no OpenTelemetry module is imported. On, the engine reports to the
    tracer and meter providers the process set up and sets none itself; it needs the
    `telemetry` extra, and an engine is not opened without it."""

    enabled: StrictBool = False


class Http(_Section):
    """The HTTP read and search API (`kb_core.httpapi`): `POST /v1/search`,
    `GET /v1/memories/{id}`, `GET /v1/memories`. It needs the `server` extra.

    Off is the default, and no variable sets any key here, so an install with no
    `kb.toml` never starts it. On, it is served without a credential only where `host` is
    `127.0.0.1`, `localhost` or `::1` and no `secret` is set. With a `secret`, every route
    but `/healthz` needs `Authorization: Bearer <secret>`. Any other host with no secret,
    and a secret whose variable is unset or empty, is refused at start: no setting opens
    the listener (`kb_core.httpapi.auth.bind_plan`).

    `secret` is a reference to an environment variable in a file, as every secret is; a
    program that builds its config in Python may pass `Secret.value(...)`. It must pass
    the push receiver's strength rule. It is a bearer token over plain HTTP: off loopback
    put TLS in front of the listener.

    `pool_max` is the listener's database connections and worker threads; `max_inflight`
    is how many requests may be in flight before the next is answered 429. Both may
    change meaning between releases."""

    enabled: StrictBool = False
    host: StrictStr = "127.0.0.1"
    port: _Port = 8050
    secret: Secret | None = None
    pool_max: Annotated[StrictInt, Field(ge=1)] = 8
    max_inflight: Annotated[StrictInt, Field(ge=1)] = 32


class Files(_Section):
    """Files that replace a shipped default. `None` means the default is used."""

    policy: StrictStr | None = None
    inference: StrictStr | None = None
    enrichment: StrictStr | None = None


class EngineConfig(_Section):
    """Everything one engine needs to know about its install."""

    database: Database = Field(default_factory=Database)
    # `[[source]]` in a file, one table per source; `sources=[...]` in Python.
    sources: tuple[Source, ...] = Field(default=(), alias="source")
    ingest: Ingest = Field(default_factory=Ingest)
    mcp: Mcp = Field(default_factory=Mcp)
    embedding: Embedding = Field(default_factory=Embedding)
    enrichment: Enrichment = Field(default_factory=Enrichment)
    telemetry: Telemetry = Field(default_factory=Telemetry)
    http: Http = Field(default_factory=Http)
    files: Files = Field(default_factory=Files)
    # Values the engine renders into its own prompt sentences; see `config.preferences`.
    preferences: Preferences = Field(default_factory=Preferences)

    @field_validator("sources", mode="before")
    @classmethod
    def _sources_are_a_list(cls, sources: object) -> object:
        """`[source]` where `[[source]]` was meant parses as one table. Said in the file's
        own terms, because the generic message for that is about tuples."""
        if isinstance(sources, (Mapping, str)):
            raise ValueError(
                "expected a list of sources; in a file each one is its own [[source]] table")
        return sources

    @field_validator("sources")
    @classmethod
    def _source_names_are_unique(cls, sources: tuple[Source, ...]) -> tuple[Source, ...]:
        """The name is the source's identity in the store: two sources under one name would
        each prune what the other wrote."""
        seen: set[str] = set()
        for source in sources:
            if source.name in seen:
                raise ValueError(f"two sources are named {source.name!r}; each needs its own name")
            seen.add(source.name)
        return sources
