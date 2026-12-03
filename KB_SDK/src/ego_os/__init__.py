"""ego-OS as one package: the engine's public names, and the `kb` command.

    from ego_os import Engine, EngineConfig, Database, Source, Secret

Every name here is the engine's own object, re-exported: `ego_os.Engine` is
`kb_core.engine.Engine`, and the config models and the loader are those of
`kb_core.config`. Nothing is defined in this package but the command.

The names are loaded the first time they are asked for, not when the package is imported.
Python imports a package before any module inside it, so whatever this file imports is
paid by every `kb` subcommand. One of them only relays messages between a client and a
listener that is already running; it must start quickly and must never load a database
driver, which importing the engine does.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # The same names, for a type checker and an editor, which do not run `__getattr__`.
    from kb_core.config import (
        CategoryPreference,
        ConceptPreferences,
        ConfigError,
        Database,
        DescriptionPreferences,
        DocumentPreferences,
        Embedding,
        EngineConfig,
        Enrichment,
        EntityPreferences,
        ExampleNames,
        Files,
        Ingest,
        LoadedConfig,
        Mcp,
        Preferences,
        Receiver,
        Secret,
        Source,
        load_config,
    )
    from kb_core.engine import Engine

    __version__: str

# The distribution this package is installed as; its version is the package's.
_DISTRIBUTION = "ego-os"

# Each public name and the module it is taken from.
_NAMES = {
    "CategoryPreference": "kb_core.config",
    "ConceptPreferences": "kb_core.config",
    "ConfigError": "kb_core.config",
    "Database": "kb_core.config",
    "DescriptionPreferences": "kb_core.config",
    "DocumentPreferences": "kb_core.config",
    "Embedding": "kb_core.config",
    "Engine": "kb_core.engine",
    "EngineConfig": "kb_core.config",
    "Enrichment": "kb_core.config",
    "EntityPreferences": "kb_core.config",
    "ExampleNames": "kb_core.config",
    "Files": "kb_core.config",
    "Ingest": "kb_core.config",
    "LoadedConfig": "kb_core.config",
    "Mcp": "kb_core.config",
    "Preferences": "kb_core.config",
    "Receiver": "kb_core.config",
    "Secret": "kb_core.config",
    "Source": "kb_core.config",
    "load_config": "kb_core.config",
}

# Written out, not derived from the table: a type checker and a linter read this list
# without running the module. A test holds the two to the same names.
__all__ = [
    "CategoryPreference",
    "ConceptPreferences",
    "ConfigError",
    "Database",
    "DescriptionPreferences",
    "DocumentPreferences",
    "Embedding",
    "Engine",
    "EngineConfig",
    "Enrichment",
    "EntityPreferences",
    "ExampleNames",
    "Files",
    "Ingest",
    "LoadedConfig",
    "Mcp",
    "Preferences",
    "Receiver",
    "Secret",
    "Source",
    "load_config",
]


def __getattr__(name: str) -> object:
    """Load a public name from the module that defines it, and keep it, so the next
    access is an ordinary attribute and this is not called again."""
    if name == "__version__":
        from importlib.metadata import version
        value: object = version(_DISTRIBUTION)
    elif name in _NAMES:
        from importlib import import_module
        value = getattr(import_module(_NAMES[name]), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_NAMES, "__version__"})
