"""Building the scheduler's sources from config.

A `Source` in the engine's config names a connector, either by import path
(`"package.module:Class"`) or as the class itself, and says how often it runs and which
options it is given. This module turns each one into the `SourceConfig` the ingest
scheduler runs. Nothing here knows any particular connector: what a class can do is read
off the class.

- **Pull or push** follows from the class. One with `fetch` is pulled on a schedule; one
  with `decode` has pushed events drained through it. A class with both, or neither, is
  refused, because the two are pruned differently and the engine will not guess.
- **Options** are validated against the class's own `Options` model, when it declares one.
  A class without one takes no options, and writing any is an error: an option that is
  silently ignored is a setting the operator believes is on.
- **Construction** is `cls.from_options(options)` when the class defines that, otherwise
  `cls(options)`, otherwise `cls()`. `from_options` is for a class whose constructor
  already has another shape that its callers rely on.
- **The configured name is the source's identity.** The instance's `source` attribute is
  set from it, for adapters and decoders alike. A connector stamps `self.source` on the
  records it produces, and that is what a node's id is derived from, while pruning,
  deletes, manifests and the sync watermark are addressed by the configured name. Were the
  two to differ, a source's nodes would be stored under one name and maintained under
  another. Setting it on the instance is also what lets one class serve two sources.

The three steps before construction are separate functions so that a config can be checked
(does the connector import, is it pull or push, are its options valid) without building
anything. Each takes `field`, the config key of the source it is looking at
(`source.<name>`), and every error is a `ConfigError` naming the setting below that key
that has to change. A connector whose whole distribution is missing is reported as that
(the built-in connectors ship in `ego-os-connectors`, which this engine does not require),
not as a module that could not be imported.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from kb_core.config import ConfigError, Source, config_error
from kb_core.ingest.config import SourceConfig
from kb_core.ingest.transforms import default_pipeline

# Import packages that ship in a distribution of their own, by top-level name. When one
# of them is absent the operator is told which distribution to install: the legacy
# sources name connectors from it, so "No module named ..." would read as a broken
# engine rather than as a package that was never installed.
_DISTRIBUTIONS = {"kb_connectors": "ego-os-connectors"}


def resolve_connector(ref: str | type, *, field: str) -> type:
    """The connector class a config entry names. A class is returned as it is; an import
    path has its module imported and the class read from it.

    Importing runs the connector's module, which is why this happens when a source is
    built and never while a config is merely loaded."""
    where = f"{field}.connector"
    if isinstance(ref, type):
        return ref
    module_name, _, attr = ref.partition(":") if isinstance(ref, str) else ("", "", "")
    if not module_name or not attr:
        raise ConfigError(where, 'expected an import path "package.module:Class" or a class')
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        distribution = _missing_distribution(module_name, exc)
        if distribution is not None:
            # The environment to fix is the one this process runs from, which kb_core
            # cannot otherwise tell apart (each service has its own). A uv project keeps
            # its environment in `.venv` inside the project, so the parent of the prefix
            # is the directory to sync in.
            raise ConfigError(
                where,
                f"{distribution} is not installed, and {module_name} is part of it. In a "
                f"checkout run `uv sync` in the project whose environment this process runs "
                f"from ({Path(sys.prefix).parent}); otherwise install {distribution} into "
                f"{sys.prefix}") from exc
        # Anything, not only ImportError: a module that fails while it is being imported
        # (a syntax error, a missing dependency of its own) is just as unusable, and the
        # operator needs the setting named rather than a traceback from inside it.
        reason = str(exc) or type(exc).__name__
        raise ConfigError(where, f"cannot import {module_name}: {reason}") from exc
    try:
        found = getattr(module, attr)
    except AttributeError:
        raise ConfigError(where, f"{module_name} has no attribute {attr}") from None
    if not isinstance(found, type):
        raise ConfigError(where, f"{module_name}:{attr} is not a class")
    return found


def _missing_distribution(module_name: str, exc: Exception) -> str | None:
    """The distribution to install when importing `module_name` failed because its own
    top-level package is absent, else `None`.

    Only that case, and each of the others would send the operator to reinstall something
    that is already there. A dependency of an installed connector that cannot be found
    is a different fault. So is a module that does not exist inside a package that does
    (a misspelt connector path, or a connector importing a sibling that is gone): the
    name Python reports missing begins with the package's name there too, which is why
    that name alone does not decide it and the package itself is looked for."""
    if not isinstance(exc, ModuleNotFoundError):
        return None
    top = module_name.partition(".")[0]
    if (exc.name or "").partition(".")[0] != top:
        return None
    try:
        installed = importlib.util.find_spec(top) is not None
    except (ImportError, ValueError):
        # The package is there in some form the import system cannot describe (a module
        # object without a spec, a finder that failed). That is not an absent install.
        return None
    return None if installed else _DISTRIBUTIONS.get(top)


def connector_mode(cls: type, *, field: str) -> Literal["pull", "push"]:
    """Whether a connector is pulled (`fetch`) or pushed to (`decode`)."""
    pulls = callable(getattr(cls, "fetch", None))
    pushes = callable(getattr(cls, "decode", None))
    if pulls == pushes:
        raise ConfigError(
            f"{field}.connector",
            f"{cls.__name__} must define exactly one of fetch (pull) or decode (push)")
    return "pull" if pulls else "push"


def validate_options(cls: type, options: Mapping[str, Any], *, field: str) -> object | None:
    """A source's options as the connector's own `Options` model, or `None` for a
    connector that declares none (and was given none).

    The error names the option (`source.<name>.options.<key>`) and is built without the
    rejected value, as every config error is: an option may hold a token."""
    model = getattr(cls, "Options", None)
    if model is None:
        if getattr(cls, "from_options", None) is not None:
            # Checked here rather than at construction so that a config check, which
            # constructs nothing, reports it too.
            raise ConfigError(
                f"{field}.connector",
                f"{cls.__name__} defines from_options but no Options model for it to receive")
        if options:
            raise ConfigError(f"{field}.options", f"{cls.__name__} takes no options")
        return None
    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        raise ConfigError(f"{field}.connector", f"{cls.__name__}.Options must be a Pydantic model")
    try:
        return model.model_validate(dict(options))
    except ValidationError as exc:
        raise _options_error(exc, field=field) from None


def build_source(spec: Source) -> SourceConfig:
    """One configured source, ready for the scheduler: its connector resolved, its options
    validated, the connector constructed and named, and its pipeline composed.

    `prune` left unset means the default for the kind of source: a pull source sees its
    whole corpus on every run, so what it no longer yields is deleted; a push source sees
    deltas, and `SourceConfig` forces pruning off for it whatever was asked."""
    field = f"source.{spec.name}"
    cls = resolve_connector(spec.connector, field=field)
    mode = connector_mode(cls, field=field)
    options = validate_options(cls, spec.options, field=field)
    connector = _construct(cls, options, field=field)
    try:
        connector.source = spec.name
    except AttributeError:
        # A frozen or slotted class. Running it under its class-level name instead would
        # file its nodes under a name the engine does not maintain.
        raise ConfigError(
            f"{field}.connector",
            f"{cls.__name__} does not let its source attribute be set; the engine names "
            "each connector after its configured source") from None
    return SourceConfig(
        source=spec.name,
        mode=mode,
        period=spec.every,
        prune=True if spec.prune is None else spec.prune,
        is_enrichable=spec.enrich,
        # A pipeline of its own for every source: the enrichment stage is this source's
        # toggle, and stages are free to keep state.
        pipeline=default_pipeline(enrichable=spec.enrich),
        adapter=connector if mode == "pull" else None,
        decoder=connector if mode == "push" else None,
        enabled=spec.enabled,
    )


def build_sources(specs: Iterable[Source]) -> list[SourceConfig]:
    """The enabled sources, in the order they were configured.

    A disabled source is left out altogether and its connector is never imported, so a
    source can be switched off on a machine where its connector is not installed."""
    return [build_source(spec) for spec in specs if spec.enabled]


def _construct(cls: type, options: object | None, *, field: str) -> Any:
    """Build the connector. `options` is what `validate_options` returned for this class,
    so it is `None` exactly when the class declares no `Options`."""
    factory = getattr(cls, "from_options", None)
    try:
        if factory is not None:
            return factory(options)
        if options is not None:
            return cls(options)
        return cls()
    except ConfigError:
        raise
    except ValidationError as exc:
        # A connector that validates something of its own while it is constructed. Same
        # rule as for the options themselves: the rejected value is not repeated.
        raise ConfigError(f"{field}.options", f"{cls.__name__}: {config_error(exc)}") from None
    except (ValueError, TypeError) as exc:
        # The constructor refused a value its own options model accepted. Still the
        # operator's setting to fix, so it is reported as one; and still a ValueError, as
        # it was before sources were built from config.
        raise ConfigError(f"{field}.options", f"{cls.__name__}: {exc}") from exc


def _options_error(exc: ValidationError, *, field: str) -> ConfigError:
    """A connector's options failing its model, placed under the source's `options` key.
    An error against the options as a whole has no key of its own to name."""
    errors = exc.errors(include_url=False, include_context=False, include_input=False)
    converted = config_error(exc)
    if errors and errors[0]["loc"]:
        return ConfigError(f"{field}.options.{converted.field}", converted.message)
    return ConfigError(f"{field}.options", converted.message)
