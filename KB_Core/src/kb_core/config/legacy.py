"""Today's inputs, read the way today's code reads them, as config values.

An install with no `kb.toml` is configured by a `sources.toml` and a set of environment
variables, each parsed at its own point of use. This module is that parsing gathered in one
place, so the loader can build the same `EngineConfig` such an install has always implied.
It is a translation, not a clean-up, and the oddities are the point:

- Three boolean variables have three different sets of "off" spellings (`off` turns the
  receiver off and leaves stamping and embedding on; an empty value turns stamping and
  embedding off and leaves the receiver on). Each keeps its own parser here, and the code
  that used to hold the parser imports it from here, so there is still exactly one.
- In `sources.toml`, `layer` and `stamp` beat their environment variables, the opposite of
  how a `kb.toml` layers. `enabled`, `is_enrichable` and `stamp` are read for their
  truthiness, so `is_enrichable = "false"` is on.
- A disabled source is left out altogether rather than carried with `enabled = false`.

Normalising any of this would change what an existing install does on its next restart.
"""
from __future__ import annotations

import os
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from pydantic import ValidationError

from kb_core.config.models import ConfigError, Secret, Source, config_error

# KB_INGEST_RECEIVER values (trimmed, case-insensitive) that turn the push receiver off.
# kb-svc.sh's ingest block accepts exactly this set (a test pins the parity).
RECEIVER_OFF_VALUES = ("0", "false", "no", "off")


def receiver_enabled(env) -> bool:
    """Whether this daemon serves the push receiver. Tenant daemons run with
    KB_INGEST_RECEIVER=0 (kb-svc.sh tenant mode): their notes arrive through the gateway.

    An empty value is on."""
    return (env.get("KB_INGEST_RECEIVER", "1") or "").strip().lower() not in RECEIVER_OFF_VALUES


def stamp_enabled(env) -> bool:
    """Whether the Obsidian source stamps a stable frontmatter id into unstamped notes
    (KB_OBSIDIAN_STAMP, default on). The value is not trimmed, an empty value is off, and
    `off` is on: that is the set the old loader compared against."""
    return env.get("KB_OBSIDIAN_STAMP", "1").lower() not in ("0", "", "false", "no")


def embedding_enabled(env) -> bool:
    """Whether nodes are embedded (KB_EMBED_ENABLED, default on). Set it to 0/false/no, or
    to nothing, to skip embedding without removing other config."""
    return env.get("KB_EMBED_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")


# The connector each legacy source is built from, as an import path. Two of the three live
# in the connectors package (`kb_connectors`), which depends on this engine; a string is
# the only way the engine may name them, and it is imported when the source is built.
LEGACY_CONNECTORS = {
    "obsidian": "kb_connectors.obsidian:ObsidianAdapter",
    "webhook": "kb_core.connectors:RecordDecoder",
    "vault": "kb_connectors.vault:VaultDecoder",
}

# Every variable the legacy source set is built from. A `kb.toml` that declares its own
# sources ignores all of them, and says so when one is set.
LEGACY_SOURCE_VARIABLES = ("KB_SOURCES_CONFIG", "KB_OBSIDIAN_VAULT", "KB_OBSIDIAN_LAYER",
                           "KB_OBSIDIAN_STAMP", "KB_VAULT_LAYER")

_SOURCES_FILE_VARIABLE = "KB_SOURCES_CONFIG"
_SOURCES_FILE_DEFAULT = "sources.toml"


@dataclass(frozen=True)
class Variable:
    """One environment variable that sets one config value: its name, the leaf it sets (in
    a config file's spelling) and the expression its old reader used."""

    name: str
    leaf: tuple[str, ...]
    read: Callable[[Mapping[str, str]], Any]
    # What the value has to be, for the message when `read` refuses it.
    expects: str = "a valid value"

    @property
    def field(self) -> str:
        return ".".join(self.leaf)


# The process-level variables. A legacy boot takes each value from here, and in a `kb.toml`
# boot each one that is present in the environment overrides the file, so a service script
# can keep handing every service its own database URL, port or receiver switch.
PROCESS_VARIABLES: tuple[Variable, ...] = (
    Variable("KB_DATABASE_URL", ("database", "url"),
             lambda env: Secret.env("KB_DATABASE_URL")),
    Variable("KB_TICK_SECONDS", ("ingest", "tick"),
             lambda env: float(env.get("KB_TICK_SECONDS", "20")), "a number of seconds"),
    Variable("KB_INGEST_RECEIVER", ("ingest", "receiver", "enabled"), receiver_enabled),
    Variable("KB_INGEST_HOST", ("ingest", "receiver", "host"),
             lambda env: env.get("KB_INGEST_HOST", "127.0.0.1")),
    Variable("KB_INGEST_PORT", ("ingest", "receiver", "port"),
             lambda env: int(env.get("KB_INGEST_PORT", "8030")), "a whole number"),
    Variable("KB_INGEST_SECRET", ("ingest", "receiver", "secret"),
             lambda env: Secret.env("KB_INGEST_SECRET")),
    Variable("KB_MCP_TRANSPORT", ("mcp", "transport"),
             lambda env: env.get("KB_MCP_TRANSPORT", "stdio").strip().lower()),
    Variable("KB_MCP_HOST", ("mcp", "host"),
             lambda env: (env.get("KB_MCP_HOST") or "127.0.0.1").strip()),
    Variable("KB_MCP_PORT", ("mcp", "port"),
             lambda env: int(env.get("KB_MCP_PORT", "3000")), "a whole number"),
)

# The variables that name a file the engine loads. A `kb.toml` has its own key for each
# (`[files]`) and the key outranks the variable; where the file leaves a key out, the
# variable still decides the path, because the loader that opens the file reads it. The
# paths are carried as written, empty string included: what an empty or missing path means
# is decided by that loader, as it always was.
FILE_VARIABLES: tuple[Variable, ...] = (
    Variable("KB_POLICY_CONFIG", ("files", "policy"),
             lambda env: env.get("KB_POLICY_CONFIG")),
    Variable("KB_INFERENCE_ROUTING", ("files", "inference"),
             lambda env: env.get("KB_INFERENCE_ROUTING")),
    Variable("KB_ENRICHMENT_CONFIG", ("files", "enrichment"),
             lambda env: env.get("KB_ENRICHMENT_CONFIG")),
)

# Variables that never override a `kb.toml`: the embed switch, which only a legacy boot
# turns into config (a `kb.toml` has `[embedding] enabled`), and the file paths above.
_LEGACY_ONLY_VARIABLES: tuple[Variable, ...] = (
    Variable("KB_EMBED_ENABLED", ("embedding", "enabled"), embedding_enabled),
    *FILE_VARIABLES,
)


def read_variable(variable: Variable, env: Mapping[str, str]) -> Any:
    """The value `variable` gives in `env` (its default when the variable is absent).

    A value its reader refuses is a `ConfigError` naming the leaf and the variable. The
    original error is deliberately not chained and its text not reused: `float()` and
    `int()` quote what they were given, and a value in the wrong variable may be a
    secret."""
    try:
        return variable.read(env)
    except ValueError:
        pass                # raised below, outside the handler, so nothing is attached to it
    raise ConfigError(variable.field, f"{variable.name} must be {variable.expects}")


def _put(data: dict, leaf: tuple[str, ...], value: Any) -> None:
    for key in leaf[:-1]:
        data = data.setdefault(key, {})
    data[leaf[-1]] = value


def legacy_values(env: Mapping[str, str] | None = None) -> tuple[dict, dict[str, str]]:
    """Every section except the sources, as today's environment sets it.

    Returns nested plain data in a config file's spelling and, for each leaf, where the
    value came from: `env:<NAME>` when the variable is present (even when it is empty),
    `default` otherwise.

    The defaults are the old readers' defaults, which differ from the models' in three
    places: the receiver is on unless switched off, the schema is `public`, where every
    existing install's tables are, and the LLM passes are on. The third is the old
    readers' default because an install with no `kb.toml` ran its passes before the
    switch existed and no variable sets it: the model's own default, off, is for an
    install that writes a `kb.toml` or builds its config in code."""
    env = os.environ if env is None else env
    data: dict = {"database": {"schema": "public", "mode": "managed"},
                  "enrichment": {"llm_passes": True}}
    provenance = {"database.schema": "default", "database.mode": "default",
                  "enrichment.llm_passes": "default"}
    for variable in (*PROCESS_VARIABLES, *_LEGACY_ONLY_VARIABLES):
        _put(data, variable.leaf, read_variable(variable, env))
        provenance[variable.field] = f"env:{variable.name}" if variable.name in env else "default"
    return data, provenance


def load_settings(env: Mapping[str, str] | None = None) -> dict:
    """Read sources.toml (path: KB_SOURCES_CONFIG env, else ./sources.toml). {} if absent."""
    env = os.environ if env is None else env
    path = env.get(_SOURCES_FILE_VARIABLE, _SOURCES_FILE_DEFAULT)
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}


def _read_settings(env: Mapping[str, str], named: str) -> dict:
    """`load_settings`, with whatever stops the file being used reported as a
    `ConfigError` on `source` that gives the path and how the process came to look there.

    A file that is absent is not a problem (`load_settings` answers `{}`). One that is
    there and cannot be read (a directory, no permission) or parsed stopped the daemon
    before as well, with a bare traceback; the commands that print a config promise one
    line naming the setting, and `kb.toml` is reported the same way."""
    how = (f"named by {_SOURCES_FILE_VARIABLE}" if _SOURCES_FILE_VARIABLE in env
           else "in the working directory")
    problem: str
    try:
        return load_settings(env)
    except tomllib.TOMLDecodeError as exc:
        problem = f"not valid TOML: {exc}"
    except UnicodeDecodeError:
        problem = "not valid TOML: the file is not UTF-8 text"
    except OSError as exc:
        problem = f"cannot be read: {exc.strerror or type(exc).__name__} ({how})"
    raise ConfigError("source", f"{named}: {problem}")


def _section(settings: Mapping, name: str) -> Mapping:
    """`[name]` from the sources file; an empty table when it is absent."""
    section = settings.get(name, {})
    if not isinstance(section, Mapping):
        raise ConfigError(f"source.{name}", f"[{name}] in the sources file must be a table")
    return section


def _origin(section: Mapping, key: str, file: str, env: Mapping[str, str],
            variable: str | None = None) -> str:
    """Where a source setting came from, in the order the old loader looked: the sources
    file, then the variable (where the setting has one), then the built-in default."""
    if key in section:
        return file
    if variable is not None and variable in env:
        return f"env:{variable}"
    return "default"


def _legacy_source(name: str, section: Mapping, *, default_period: int,
                   options: dict[str, Any]) -> Source:
    """One enabled legacy source. `period_seconds` goes through `int()` exactly as before,
    so `"120"` is two minutes and `12.7` is twelve seconds.

    A negative period is carried as zero. The old loader passed it to the scheduler as it
    was, and the scheduler runs any period that is not above zero once per heartbeat, so
    `-5` has always meant what `0` means. A `kb.toml` `every` is held to the stricter rule
    (no negative durations); an install that has not opted in keeps starting."""
    # Both errors are raised outside their handlers, so the original is not even attached as
    # context: int() and a validation error each carry the value they were given.
    try:
        every = max(timedelta(0),
                    timedelta(seconds=int(section.get("period_seconds", default_period))))
    except (ValueError, TypeError, OverflowError):
        every = None
    if every is None:
        raise ConfigError(f"source.{name}.every",
                          f"period_seconds in [{name}] of the sources file must be a whole "
                          "number of seconds")
    try:
        return Source(name=name, connector=LEGACY_CONNECTORS[name], every=every,
                      enrich=bool(section.get("is_enrichable", True)), options=options)
    except ValidationError as exc:
        error = config_error(exc)
    raise ConfigError(f"source.{name}.{error.field}", error.message)


def legacy_sources(env: Mapping[str, str] | None = None, *, settings: Mapping | None = None,
                   provenance: dict[str, str] | None = None) -> list[Source]:
    """The enabled source set as `sources.toml` toggles and the environment describe it:
    obsidian, webhook, vault, in that order, each present only when it is switched on.

    `settings` is the parsed sources file (read with `load_settings` when omitted).
    `provenance`, when given, is filled with one entry per leaf of each source returned:
    `file:<the sources file as it was named>` for a key read from the file, `env:<NAME>`
    for a variable, `default` otherwise."""
    env = os.environ if env is None else env
    named = env.get(_SOURCES_FILE_VARIABLE, _SOURCES_FILE_DEFAULT)
    if settings is None:
        settings = _read_settings(env, named)
    file = f"file:{named}"
    record: dict[str, str] = {} if provenance is None else provenance
    sources: list[Source] = []

    def add(name: str, section: Mapping, *, default_period: int, options: dict[str, Any],
            option_origins: dict[str, str]) -> None:
        sources.append(_legacy_source(name, section, default_period=default_period,
                                      options=options))
        record.update({
            f"source.{name}.connector": "default",
            f"source.{name}.every": _origin(section, "period_seconds", file, env),
            f"source.{name}.enrich": _origin(section, "is_enrichable", file, env),
            f"source.{name}.enabled": _origin(section, "enabled", file, env),
            f"source.{name}.prune": "default",
            **{f"source.{name}.options.{key}": origin for key, origin in option_origins.items()},
        })

    obs = _section(settings, "obsidian")
    vault = env.get("KB_OBSIDIAN_VAULT")
    if vault and obs.get("enabled", True):
        # The whole vault sits under one source layer (default "Obsidian"); a sources.toml
        # `layer` or KB_OBSIDIAN_LAYER="" disables it. The file's key wins over the variable,
        # for `stamp` as well.
        layer = obs.get("layer", env.get("KB_OBSIDIAN_LAYER", "Obsidian"))
        stamp = bool(obs.get("stamp", stamp_enabled(env)))
        add("obsidian", obs, default_period=300,
            options={"vault": vault, "layer": layer or "", "stamp": stamp},
            option_origins={
                "vault": "env:KB_OBSIDIAN_VAULT",
                "layer": _origin(obs, "layer", file, env, "KB_OBSIDIAN_LAYER"),
                "stamp": _origin(obs, "stamp", file, env, "KB_OBSIDIAN_STAMP")})

    wh = _section(settings, "webhook")
    if wh.get("enabled", False):
        add("webhook", wh, default_period=60, options={}, option_origins={})

    va = _section(settings, "vault")
    if va.get("enabled", False):
        layer = va.get("layer", env.get("KB_VAULT_LAYER", "Obsidian"))
        add("vault", va, default_period=20, options={"layer": layer or ""},
            option_origins={"layer": _origin(va, "layer", file, env, "KB_VAULT_LAYER")})

    return sources
