"""ego-OS as one package: the engine's public names, and the `kb` command.

    from ego_os import Engine, EngineConfig, Database, Source, Secret

    from ego_os import Memories
    from ego_os import AsyncMemories

Every name here is the engine's own object, re-exported: `ego_os.Engine` is
`kb_core.engine.Engine`, the config models and the loader are those of
`kb_core.config`, `JsonFormatter` is that of `kb_core.logs`, and `Memories`, its async
form `AsyncMemories`, the types they return, the errors they raise, `memory_id`, `unframe`
and `UNTRUSTED_NOTE` are those of `kb_core.memories`. Nothing is defined in this package
but the command.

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
        Http,
        Ingest,
        LoadedConfig,
        Mcp,
        Preferences,
        Receiver,
        Secret,
        Source,
        Telemetry,
        load_config,
    )
    from kb_core.engine import Engine
    from kb_core.logs import JsonFormatter
    from kb_core.memories import (
        AsyncMemories,
        Confidence,
        Conflict,
        Hit,
        InvalidRequest,
        Memories,
        MemoriesError,
        Memory,
        NotFound,
        Page,
        SearchResults,
        StartupError,
        TooLarge,
        UNTRUSTED_NOTE,
        Unavailable,
        UntrustedText,
        memory_id,
        unframe,
    )

    __version__: str

# The distribution this package is installed as; its version is the package's.
_DISTRIBUTION = "ego-os"

# Each public name and the module it is taken from.
_NAMES = {
    "AsyncMemories": "kb_core.memories",
    "CategoryPreference": "kb_core.config",
    "ConceptPreferences": "kb_core.config",
    "Confidence": "kb_core.memories",
    "ConfigError": "kb_core.config",
    "Conflict": "kb_core.memories",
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
    "Hit": "kb_core.memories",
    "Http": "kb_core.config",
    "Ingest": "kb_core.config",
    "InvalidRequest": "kb_core.memories",
    "JsonFormatter": "kb_core.logs",
    "LoadedConfig": "kb_core.config",
    "Mcp": "kb_core.config",
    "Memories": "kb_core.memories",
    "MemoriesError": "kb_core.memories",
    "Memory": "kb_core.memories",
    "NotFound": "kb_core.memories",
    "Page": "kb_core.memories",
    "Preferences": "kb_core.config",
    "Receiver": "kb_core.config",
    "SearchResults": "kb_core.memories",
    "Secret": "kb_core.config",
    "Source": "kb_core.config",
    "StartupError": "kb_core.memories",
    "Telemetry": "kb_core.config",
    "TooLarge": "kb_core.memories",
    "UNTRUSTED_NOTE": "kb_core.memories",
    "Unavailable": "kb_core.memories",
    "UntrustedText": "kb_core.memories",
    "load_config": "kb_core.config",
    "memory_id": "kb_core.memories",
    "unframe": "kb_core.memories",
}

# Written out, not derived from the table: a type checker and a linter read this list
# without running the module. A test holds the two to the same names.
__all__ = [
    "AsyncMemories",
    "CategoryPreference",
    "ConceptPreferences",
    "Confidence",
    "ConfigError",
    "Conflict",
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
    "Hit",
    "Http",
    "Ingest",
    "InvalidRequest",
    "JsonFormatter",
    "LoadedConfig",
    "Mcp",
    "Memories",
    "MemoriesError",
    "Memory",
    "NotFound",
    "Page",
    "Preferences",
    "Receiver",
    "SearchResults",
    "Secret",
    "Source",
    "StartupError",
    "Telemetry",
    "TooLarge",
    "UNTRUSTED_NOTE",
    "Unavailable",
    "UntrustedText",
    "load_config",
    "memory_id",
    "unframe",
]


# Hidden from a type checker, and only from it. A checker that sees a module-level
# `__getattr__` gives every name the module does not declare that function's return type,
# so `from ego_os import NotAName` would pass as an `object`. Without it the checker knows
# exactly the names imported above, and a misspelt name or one that is not public is an
# error in the caller's own code. At run time this is defined as it always was.
if not TYPE_CHECKING:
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
