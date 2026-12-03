"""Deprecated: the connector contract moved to `kb_core.connectors`.

This module re-exports the names it used to define, so code written against the old path
keeps working for one release. They are the same objects, not copies: an `isinstance`
check against `Adapter` gives one answer whichever path it was imported from.
"""

import warnings

warnings.warn(
    "kb_core.adapters.base is deprecated and will be removed in the next release; "
    "import from kb_core.connectors",
    DeprecationWarning, stacklevel=2)

from kb_core.connectors.base import (  # noqa: E402  (the warning comes first on purpose)
    DEFAULT_INGESTOR,
    Adapter,
    DefaultIngestor,
    Ingestor,
    PushDecoder,
    SyncResult,
    write_counter,
)

__all__ = [
    "SyncResult",
    "write_counter",
    "Ingestor",
    "DefaultIngestor",
    "DEFAULT_INGESTOR",
    "Adapter",
    "PushDecoder",
]
