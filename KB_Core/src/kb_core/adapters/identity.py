"""Deprecated: the identity strategies moved to `kb_core.connectors`.

This module re-exports the names it used to define, so code written against the old path
keeps working for one release. They are the same objects, not copies.
"""

import warnings

warnings.warn(
    "kb_core.adapters.identity is deprecated and will be removed in the next release; "
    "import from kb_core.connectors",
    DeprecationWarning, stacklevel=2)

from kb_core.connectors.identity import (  # noqa: E402  (the warning comes first on purpose)
    FrontmatterIdentity,
    IdentityStrategy,
    Observation,
    PathIdentity,
)

__all__ = ["Observation", "IdentityStrategy", "PathIdentity", "FrontmatterIdentity"]
