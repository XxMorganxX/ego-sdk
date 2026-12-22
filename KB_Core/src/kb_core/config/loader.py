"""Resolve the `EngineConfig` a process runs with, and say where every value came from.

There are two boots and a process is in exactly one:

- **`kb.toml`**, when the caller passes a path or `KB_CONFIG` names one. Nothing else makes
  a process read the file: there is no lookup in the working directory, so an install that
  has not opted in cannot be changed by a file that happens to be lying there. The one
  caller that passes `./kb.toml` without being asked is the `kb` command, which decides
  that with `command_config_path` before it calls the loader.
- **Legacy**, otherwise: `sources.toml` and the environment, translated by
  `kb_core.config.legacy` into the same model.

A tenant process (`KB_TENANT` naming anyone but the owner) is always a legacy boot. The
`kb.toml` is the owner's, sources included, and a tenant daemon started from the owner's
environment must never ingest them; it is the rule `load_policy` applies to
`./policy.toml`.

In a `kb.toml` boot the layers are, lowest first: the models' defaults, the file, the
process-level variables that are present in the environment, and values passed in code.
The three `[files]` paths are the exception to that order: there the file outranks the
path's variable, which decides only a key the file leaves out.
Sources do not layer: a file that declares any `[[source]]` replaces the legacy source
inputs outright, and the result carries a notice when there was something to ignore.

Nothing here prints. A caller reports `LoadedConfig.notices` itself, so a library user is
not written to behind their back and a command can choose its stream.
"""
from __future__ import annotations

import copy
import os
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ValidationError

from kb_core.config.legacy import (
    FILE_VARIABLES,
    LEGACY_SOURCE_VARIABLES,
    PROCESS_VARIABLES,
    embedding_enabled,
    legacy_sources,
    legacy_values,
    read_variable,
)
from kb_core.config.models import (
    ConfigError,
    Database,
    EngineConfig,
    Files,
    Source,
    config_error,
)
from kb_core.policy import _tenant_process

# The variable that names a `kb.toml`.
CONFIG_ENV = "KB_CONFIG"
# The engine's own variable for the database URL: what `[database] url` names when a
# kb.toml leaves it out, and all an install with no kb.toml has.
_DATABASE_URL_ENV = "KB_DATABASE_URL"

# The notice for an enrichment path that the LLM-pass switch leaves unread.
_ENRICHMENT_NOT_READ = ("[files] enrichment is not read: "
                        "[enrichment] llm_passes = false runs no LLM pass")

@dataclass(frozen=True)
class LoadedConfig:
    """A resolved config and how it was arrived at."""

    config: EngineConfig
    # Dotted leaf, in model order, to where its value came from: "default",
    # "file:<absolute path>", "env:<NAME>" or "code". One entry per leaf of `config`;
    # a source's leaves are keyed by its name (`source.<name>.every`).
    provenance: Mapping[str, str]
    # Things the operator should be told once: an input that was set and ignored.
    notices: tuple[str, ...]
    # The `kb.toml` that was read, resolved; None for a legacy boot.
    path: Path | None
    # Who supplied the source list: "legacy" (translated from `sources.toml` and the
    # environment, in either boot), "file" (the `kb.toml` declares `[[source]]`) or "code"
    # (passed in `overrides`). A command that offers a shortcut for one of the legacy
    # inputs asks this to know whether the shortcut would have any effect.
    source_origin: str = "legacy"

    @property
    def legacy(self) -> bool:
        """True when no `kb.toml` was read."""
        return self.path is None


def _walk(model: type[BaseModel], prefix: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    """Every leaf of `model` in declaration order, in a config file's spelling. A field
    whose type is another model is a section and is descended into; anything else,
    the source list included, is a leaf."""
    for name, info in model.model_fields.items():
        path = (*prefix, info.alias or name)
        if isinstance(info.annotation, type) and issubclass(info.annotation, BaseModel):
            yield from _walk(info.annotation, path)
        else:
            yield path


# Derived from the models, so a field added there gets layering and provenance here without
# a second list to keep in step.
# The two settings whose Python name differs from the one a config file writes.
_SOURCES_FIELD, _SCHEMA_FIELD = "sources", "schema_name"
_SOURCE_KEY = EngineConfig.model_fields[_SOURCES_FIELD].alias
_SCHEMA_KEY = Database.model_fields[_SCHEMA_FIELD].alias
_LEAVES = tuple(path for path in _walk(EngineConfig) if path != (_SOURCE_KEY,))
_SECTIONS = frozenset(path[:depth] for path in _LEAVES for depth in range(1, len(path)))
# A source's own leaves. Its name is in the key and each option gets an entry of its own.
_SOURCE_LEAVES = tuple(name for name in Source.model_fields if name not in ("name", "options"))


def config_path(env: Mapping[str, str] | None = None) -> Path | None:
    """The `kb.toml` this process was told to read: `KB_CONFIG`, trimmed, when it is set to
    something and this is not a tenant process; otherwise None.

    The path is returned as it was written. It is not made absolute and not checked for
    existence: `load_config` does both and reports what is wrong."""
    env = os.environ if env is None else env
    if _tenant_process(env) is not None:
        return None
    named = (env.get(CONFIG_ENV) or "").strip()
    return Path(named) if named else None


def tenant_process(env: Mapping[str, str] | None = None) -> str | None:
    """The slug of the tenant this process serves, or None for the owner's process:
    `KB_TENANT` unset, blank or `owner`.

    The rule itself belongs to the policy loader, which must not hand the owner's policy
    to a tenant. It is public here because the two functions around this one depend on
    it, and a command that starts the owner's services has to ask the same question with
    the same answer."""
    return _tenant_process(os.environ if env is None else env)


# The file the `kb` command reads from the working directory when nothing names another.
_COMMAND_DEFAULT = "kb.toml"


def command_config_path(explicit: str | os.PathLike | None = None, *,
                        env: Mapping[str, str] | None = None) -> Path | None:
    """The path the `kb` command hands to `load_config`, or None to let the loader decide.

    The `kb` command is the one entry point that looks in the working directory: a host
    that ran `kb` in the directory that holds its `kb.toml` meant that file. Every other
    entry point keeps the loader's rule and reads a file only when it is named. In order:

    - `explicit`, the path given on the command line, as written;
    - None when `KB_CONFIG` names something: the loader reads that variable itself, and
      says so in its errors;
    - `kb.toml` in the working directory, when it is there and this is not a tenant
      process. A tenant process never reads the owner's `kb.toml`, and handing the loader a
      path would make it refuse the start instead of ignoring the file;
    - None otherwise, which is the boot from the environment.

    It lives here, beside `config_path`, because it depends on the same two rules (what
    counts as `KB_CONFIG` being set, and what a tenant process is) and must not drift from
    them. Like `config_path` it returns the path as written and checks nothing about an
    explicit one."""
    env = os.environ if env is None else env
    if explicit is not None:
        return Path(explicit)
    if (env.get(CONFIG_ENV) or "").strip():
        return None
    if _tenant_process(env) is None and Path(_COMMAND_DEFAULT).is_file():
        return Path(_COMMAND_DEFAULT)
    return None


def require_supported(config: EngineConfig) -> None:
    """Refuse a config that parses but that no engine can be opened with.

    Two things are left to refuse. A `[database] schema` that Postgres reserves for
    itself, which is `information_schema` and every name starting `pg_`: the model's
    pattern admits them because they are well-formed identifiers, but nobody may create a
    table there. Any other schema is honoured, with either mode, and so is `public`. And
    `[telemetry] enabled = true` where the `telemetry` extra is not installed, refused
    with the one line every missing extra gives (`kb_core.extras.message`).

    The message is one fixed text and does not repeat the name: no config error repeats a
    rejected value.

    Separate from `load_config` on purpose: loading and showing a config must work for a
    file the engine will not open with. Whatever opens an engine calls this, and so does
    the check command, so a file that passes the check is a file the engine opens."""
    name = config.database.schema_name
    if name == "information_schema" or name.startswith("pg_"):
        raise ConfigError("database.schema",
                          "this name is reserved by Postgres (information_schema, and every "
                          "name starting pg_); choose another")
    if config.telemetry.enabled:
        # Imported here: only a config that switches telemetry on asks.
        from kb_core import telemetry

        problem = telemetry.unavailable()
        if problem is not None:
            raise ConfigError(telemetry.CONFIG_FIELD, problem)


def database_target(env: Mapping[str, str] | None = None) -> tuple[str, str]:
    """The `(schema, mode)` a process that opens no engine should use for the owner's
    database: `("public", "managed")` unless this process was told to read a `kb.toml`
    (`config_path`), then that file's `[database]`, held to `require_supported`.

    For the commands that run beside the engine without being one (the backup, the health
    check): they must look at the schema the engine keeps its tables in, and they must not
    start reading a file nobody named. With no file named nothing is read at all, so an
    install that has not opted in gets the answer it always had, and so does a tenant
    process, which never reads the owner's `kb.toml`.

    Raises `ConfigError` exactly as `load_config` and `require_supported` do."""
    env = os.environ if env is None else env
    if config_path(env) is None:
        return "public", "managed"
    config = load_config(env=env).config
    require_supported(config)
    return config.database.schema_name, config.database.mode


def database_url(env: Mapping[str, str] | None = None) -> tuple[str | None, str]:
    """The owner's database URL for a command that was given none on its command line,
    and the name of the variable it is read from: `(url, variable)`, with `url` None when
    that variable is not set, so that the caller can name it.

    When this process was told to read a `kb.toml` (`config_path`), it is that file's
    `[database] url`: the variable the file names, or `KB_DATABASE_URL` when that one is
    set, which the loader lets win. With no file named it is `KB_DATABASE_URL`, and
    nothing is read. So a command pointed at a `kb.toml` opens the database that file
    names, as the daemons do, and one that was not behaves as it always did. A tenant
    process never reads the owner's `kb.toml`, so there it is `KB_DATABASE_URL` too.

    The sibling of `database_target`, for the same commands. Raises `ConfigError` exactly
    as `load_config` does."""
    env = os.environ if env is None else env
    if config_path(env) is None:
        return (env.get(_DATABASE_URL_ENV) or None), _DATABASE_URL_ENV
    url = load_config(env=env).config.database.url
    return (url.resolve(env) or None), (url.env_name or _DATABASE_URL_ENV)


def load_config(path: str | os.PathLike | None = None, *,
                env: Mapping[str, str] | None = None,
                overrides: Mapping[str, Any] | None = None) -> LoadedConfig:
    """Resolve the config for this process.

    `path` names a `kb.toml` and beats `KB_CONFIG`. With neither, this is a legacy boot.
    `env` is the environment to read (the process's own when omitted); nothing outside it
    is consulted. `overrides` is nested plain data in a config file's spelling, applied
    last with provenance `code`; a `source` list there replaces the whole list.

    Raises `ConfigError` naming the setting, and the variable when a variable supplied the
    value. The message never repeats a rejected value."""
    env = os.environ if env is None else env
    tenant = _tenant_process(env)
    notices: list[str] = []
    if path is not None:
        if tenant is not None:
            raise ConfigError(
                "config", f"KB_TENANT={tenant} is a tenant process and never reads kb.toml, "
                f"so {os.fspath(path)} is refused; start it without a config path")
        named, how = Path(path), "the path argument"
    else:
        named, how = config_path(env), CONFIG_ENV
        if tenant is not None and (env.get(CONFIG_ENV) or "").strip():
            notices.append(f"{CONFIG_ENV} is ignored under KB_TENANT={tenant}: "
                           "a tenant process never reads kb.toml")
    overrides = _file_spelling(overrides or {})
    if named is None:
        return _legacy_boot(env, overrides, notices)
    return _file_boot(named, how, env, overrides, notices)


# ---- the two boots ----------------------------------------------------------------------

def _legacy_boot(env: Mapping[str, str], overrides: Mapping[str, Any],
                 notices: list[str]) -> LoadedConfig:
    data, provenance = legacy_values(env)
    # The legacy inputs set none of the leaves added since (the preferences): each is the
    # model's default unless `overrides` says otherwise.
    for leaf in _LEAVES:
        provenance.setdefault(".".join(leaf), "default")
    source_provenance: dict[str, str] | None = None
    if _SOURCE_KEY not in overrides:
        source_provenance = {}
        data[_SOURCE_KEY] = legacy_sources(env, provenance=source_provenance)
    _apply(data, provenance, overrides, "code")
    config = _validate(data, provenance)
    _record_sources(config, provenance, source_provenance, "code")
    return _loaded(config, provenance, notices, None,
                   "code" if source_provenance is None else "legacy")


def _file_boot(named: Path, how: str, env: Mapping[str, str], overrides: Mapping[str, Any],
               notices: list[str]) -> LoadedConfig:
    path = named.resolve()
    raw = _read(path, how)
    _require_file_spelling(raw)
    # The file is validated on its own first. Layered straight away, a mistake in it would
    # stay hidden for as long as a variable happened to cover that key.
    _validate(raw, {})
    label = f"file:{path}"
    data = copy.deepcopy(raw)
    provenance = {".".join(leaf): "default" for leaf in _LEAVES}
    _mark(provenance, raw, label)

    # A path in the file is relative to the file, not to wherever the process was started.
    files = data.get("files", {})
    for key in Files.model_fields:
        value = files.get(key)
        if value and not os.path.isabs(value):
            files[key] = str((path.parent / value).resolve())

    # A `[files]` key the file leaves out is still decided by that file's own variable
    # when it is set: the loader that opens the file reads it. It is carried here, as a
    # layer below the file and exactly as written, so the resolved config names the path
    # in force and where it came from instead of reporting the key as unset.
    for variable in FILE_VARIABLES:
        if variable.name in env and not _has(raw, variable.leaf):
            _put(data, variable.leaf, read_variable(variable, env))
            provenance[variable.field] = f"env:{variable.name}"

    for variable in PROCESS_VARIABLES:
        if variable.name in env:            # present, even if empty: the old readers' rule
            _put(data, variable.leaf, read_variable(variable, env))
            provenance[variable.field] = f"env:{variable.name}"

    source_provenance: dict[str, str] | None = None
    source_label, source_origin = label, "legacy"
    if raw.get(_SOURCE_KEY):
        source_origin = "file"
        if _legacy_source_inputs(env):
            # One text for every process, so it claims only what holds in all of them.
            notices.append(
                "kb.toml declares [[source]] entries; the engine's sources come from them "
                "and the legacy source inputs are ignored "
                f"(sources.toml, {', '.join(LEGACY_SOURCE_VARIABLES)})")
    elif _SOURCE_KEY not in overrides:
        source_provenance = {}
        data[_SOURCE_KEY] = legacy_sources(env, provenance=source_provenance)
    if _SOURCE_KEY in overrides:
        source_label = source_origin = "code"

    _apply(data, provenance, overrides, "code")
    config = _validate(data, provenance)
    _record_sources(config, provenance, source_provenance, source_label)

    if "KB_EMBED_ENABLED" in env and embedding_enabled(env) != config.embedding.enabled:
        notices.append("KB_EMBED_ENABLED is ignored in a kb.toml boot; [embedding] enabled = "
                       f"{str(config.embedding.enabled).lower()} applies")
    return _loaded(config, provenance, notices, path, source_origin)


def _loaded(config: EngineConfig, provenance: dict[str, str], notices: list[str],
            path: Path | None, source_origin: str) -> LoadedConfig:
    """The result, with provenance put in model order (the sources between `database` and
    `ingest`, where the model has them) and made read-only.

    Also where either boot says that an enrichment path is carried and never read: with
    `[enrichment] llm_passes = false` no pass is loaded, so a `[files] enrichment` that the
    file, its variable or code set is allowed and has no effect."""
    if not config.enrichment.llm_passes and config.files.enrichment is not None:
        notices.append(_ENRICHMENT_NOT_READ)
    ordered: dict[str, str] = {}
    for leaf in _walk(EngineConfig):
        if leaf == (_SOURCE_KEY,):
            prefix = f"{_SOURCE_KEY}."
            ordered.update({k: v for k, v in provenance.items() if k.startswith(prefix)})
        else:
            ordered[".".join(leaf)] = provenance[".".join(leaf)]
    return LoadedConfig(config=config, provenance=MappingProxyType(ordered),
                        notices=tuple(notices), path=path, source_origin=source_origin)


# ---- reading, layering, validating ------------------------------------------------------

def _read(path: Path, how: str) -> dict:
    """The parsed file. Anything that stops it being read is a `ConfigError` on `config`
    that gives the path and how the process came to be looking there."""
    problem: str
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        problem = f"no such file (named by {how})"
    except tomllib.TOMLDecodeError as exc:
        problem = f"not valid TOML: {exc}"
    except UnicodeDecodeError:
        problem = "not valid TOML: the file is not UTF-8 text"
    except OSError as exc:
        problem = f"cannot be read: {exc.strerror or type(exc).__name__} (named by {how})"
    raise ConfigError("config", f"{path}: {problem}")


def _validate(data: Mapping[str, Any], provenance: Mapping[str, str]) -> EngineConfig:
    """`data` as an `EngineConfig`, or a `ConfigError` for the first thing wrong with it.

    When the offending value came from a variable the message names the variable: the
    operator has to find it, and the leaf alone points at a file that may not exist.

    The error is raised outside the handler, so the validation error, which holds the
    rejected input, is not attached to it as cause or context."""
    try:
        return EngineConfig.model_validate(data)
    except ValidationError as exc:
        error = config_error(exc)
    origin = provenance.get(error.field, "")
    if origin.startswith("env:"):
        error = ConfigError(error.field, f"{error.message} (set by {origin.removeprefix('env:')})")
    raise error


def with_origin(error: ConfigError, provenance: Mapping[str, str],
                config_file: Path | None = None) -> ConfigError:
    """`error`, saying where the value of its setting came from when the setting's key is
    not something the operator wrote in `config_file`.

    For a refusal found after loading, such as a source option its connector rejects:
    `provenance` is `LoadedConfig.provenance`. A value a variable supplied gets
    `(set by NAME)`, the rule `_validate` applies to its own errors. A value read from
    another file (the legacy `sources.toml`) gets `(set in <file>)`. A value from
    `config_file` itself, a default, or code is returned as it was: its key already names
    it."""
    origin = provenance.get(error.field, "")
    if origin.startswith("env:"):
        return ConfigError(error.field,
                           f"{error.message} (set by {origin.removeprefix('env:')})")
    if origin.startswith("file:") and (config_file is None
                                       or origin != f"file:{config_file}"):
        return ConfigError(error.field,
                           f"{error.message} (set in {origin.removeprefix('file:')})")
    return error


def _require_file_spelling(raw: Mapping[str, Any]) -> None:
    """Refuse the two Python spellings (`sources`, `schema_name`) in a file.

    The models accept a field under its Python name as well as its file name, which is
    what lets a program write `EngineConfig(sources=[...])`. A file that used the Python
    name would get past validation and then go wrong quietly: `[[sources]]` is not seen as
    the file's source list, so the legacy sources are laid in beside it and the error that
    follows names `source`, the key the operator did not write; `schema_name` is applied
    but reported as a default, because provenance looks for `schema`. So a file has one
    spelling, and the error names the key as it was written and the one to use."""
    if _SOURCES_FIELD in raw:
        raise ConfigError(
            _SOURCES_FIELD, f"unknown key; write each source as a [[{_SOURCE_KEY}]] table")
    database = raw.get("database")
    if isinstance(database, Mapping) and _SCHEMA_FIELD in database:
        raise ConfigError(f"database.{_SCHEMA_FIELD}",
                          f"unknown key; a config file spells this setting {_SCHEMA_KEY!r}")


def _file_spelling(overrides: Mapping[str, Any]) -> dict[str, Any]:
    """`overrides` with the two keys that have a Python spelling (`sources`,
    `schema_name`) respelt as a file writes them, so layering and provenance have one
    name for each."""
    respelt = dict(overrides)
    _respell(respelt, _SOURCES_FIELD, _SOURCE_KEY, _SOURCE_KEY)
    database = respelt.get("database")
    if isinstance(database, Mapping):
        respelt["database"] = database = dict(database)
        _respell(database, _SCHEMA_FIELD, _SCHEMA_KEY, f"database.{_SCHEMA_KEY}")
    return respelt


def _respell(table: dict[str, Any], python_name: str, file_name: str, field: str) -> None:
    if python_name in table:
        if file_name in table:
            raise ConfigError(field, f"given twice, as {file_name!r} and as {python_name!r}")
        table[file_name] = table.pop(python_name)


def _put(data: dict, leaf: tuple[str, ...], value: Any) -> None:
    for key in leaf[:-1]:
        data = data.setdefault(key, {})
    data[leaf[-1]] = value


def _has(data: Mapping[str, Any], leaf: tuple[str, ...]) -> bool:
    for key in leaf:
        if not isinstance(data, Mapping) or key not in data:
            return False
        data = data[key]
    return True


def _mark(provenance: dict[str, str], layer: Mapping[str, Any], label: str) -> None:
    """Every leaf `layer` sets now comes from `label`."""
    for leaf in _LEAVES:
        if _has(layer, leaf):
            provenance[".".join(leaf)] = label


def _apply(data: dict, provenance: dict[str, str], layer: Mapping[str, Any], label: str) -> None:
    """Lay `layer` over `data`: sections merge, leaves (and the source list) replace."""
    _merge(data, layer, ())
    _mark(provenance, layer, label)


def _merge(data: dict, layer: Mapping[str, Any], prefix: tuple[str, ...]) -> None:
    for key, value in layer.items():
        path = (*prefix, key)
        if path not in _SECTIONS:
            # A leaf, or a key the models do not know, which validation then reports.
            data[key] = value
            continue
        if not isinstance(value, Mapping):
            # A model instance would validate, but which of its values were set on purpose
            # is no longer knowable, and provenance would be a guess.
            raise ConfigError(".".join(path), "expected a mapping of settings")
        _merge(data.setdefault(key, {}), value, path)


def _legacy_source_inputs(env: Mapping[str, str]) -> bool:
    """Whether anything that would have configured a legacy source is present. The vault
    variable counts only when it is non-empty: the service script always exports it,
    empty when the install has no vault, and an empty value never made a source."""
    for name in LEGACY_SOURCE_VARIABLES:
        if env.get(name) if name == "KB_OBSIDIAN_VAULT" else name in env:
            return True
    return Path("sources.toml").is_file()


def _record_sources(config: EngineConfig, provenance: dict[str, str],
                    translated: dict[str, str] | None, label: str) -> None:
    """Add the sources' leaves to `provenance`. `translated` is what the legacy translation
    recorded, when it supplied the list; a list written in the file or passed in code gets
    `label` for each value that was actually given and `default` for the rest."""
    if translated is not None:
        provenance.update(translated)
        return
    for source in config.sources:
        given = source.model_fields_set
        for leaf in _SOURCE_LEAVES:
            provenance[f"{_SOURCE_KEY}.{source.name}.{leaf}"] = label if leaf in given else "default"
        for key in source.options:
            provenance[f"{_SOURCE_KEY}.{source.name}.options.{key}"] = label
